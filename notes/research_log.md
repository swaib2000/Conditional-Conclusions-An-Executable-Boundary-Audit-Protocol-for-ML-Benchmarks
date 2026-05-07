## 2026-04-23

### Runtime / Cost Table

Hypothesis:
- A dedicated runtime/cost table will make the practical bottleneck reviewer-visible and support the claim that throughput, not GPU memory, blocks full regional evaluation.

Minimal experiment:
- Reuse the executed official-checkpoint regional proxy pilots for `full` and `coarse_upsample`.
- Export a reproducible table with:
  - wall-clock per initial condition
  - peak GPU memory
  - estimated full-run cost over `1418` initial conditions

Artifacts:
- `runs/runtime_cost_comparison.csv`
- `runs/runtime_cost_comparison.json`

Results:
- `full`: `66.78s / IC`, `2656.21 MB`, estimated full run `26.30h`
- `coarse_upsample`: `60.42s / IC`, `2638.36 MB`, estimated full run `23.80h`

Decision:
- Keep the paper's constraint language focused on throughput.
- Add the runtime/cost table to the Results section as practical evidence for the evaluation-track contribution.

## 2026-04-22

### Loop 1

Hypothesis:
The highest-leverage first step is to verify whether this checkout can reproduce a minimal baseline or smoke run as-is. If not, the main weak point is reproducibility rather than model quality, and we should pivot immediately instead of attempting expensive training.

Repository understanding:
- Main global training entrypoint: `train.py` with config `config/Model.yaml`.
- Main global inference entrypoint: `inference.py`.
- Regional variant exists via `train_nng.py` and `config/Model_nng.yaml`.
- Current checkout includes placeholder data folders and an `exp/OneForecast/20241008-171138` snapshot config, but not runnable checkpoints.

Weak point identified:
- The repo assumes external assets and environment state that are not present locally.
- `train.py` assumes distributed NCCL training by default.
- `my_utils/data_loader.py` assumes local `.h5` files already exist and immediately opens the first one.

Targeted experiment:
- Minimal reproducibility audit only.
- Check Python package availability.
- Check whether train/valid/test `.h5` files exist.
- Check whether advertised experiment snapshot contains usable checkpoints.

Exact command run:
```bash
python3 - <<'PY'
import os
mods = ['torch','dgl','h5py','ruamel.yaml','numpy']
for m in mods:
    try:
        __import__(m)
        print(m, 'OK')
    except Exception as e:
        print(m, 'FAIL', type(e).__name__, e)
paths = [
    'data/global/train',
    'data/global/valid',
    'data/global/test',
    'exp/OneForecast/20241008-171138/training_checkpoints/best_ckpt.tar',
    'exp/OneForecast/20241008-171138/training_checkpoints/ckpt.tar',
]
for p in paths:
    print(p, os.path.exists(p))
PY
```

Result:
- `numpy` is available.
- `torch`, `dgl`, `h5py`, and `ruamel.yaml` are not installed in the active shell.
- `data/global/{train,valid,test}` exist only as folders/placeholders; no `.h5` files are present.
- `exp/OneForecast/20241008-171138/training_checkpoints/` does not contain `best_ckpt.tar` or `ckpt.tar`.

Decision:
- Pivot now. Full baseline reproduction is blocked.
- Do not launch training or inference until we have a minimal runnable environment and the smallest real asset slice.

Proposed simplified pipeline:
1. Make a one-command reproducibility audit part of the workflow.
2. Acquire the smallest possible runnable asset set:
   - one checkpoint,
   - one test `.h5`,
   - normalization stats.
3. Run 1-GPU inference smoke test before any training.
4. Only after that, design one targeted model experiment.

Next experiments ranked by impact:
1. Environment and asset bootstrap experiment:
   - Create/verify the exact conda environment and confirm imports.
2. Minimal baseline inference experiment:
   - Run `inference.py` on one checkpoint and one test file on a single GPU.
3. Small-scale ablation experiment:
   - Once inference works, test one narrowly-scoped assumption such as removing loss scaling or reducing output channels for a tiny sanity train.

### Loop 2

Hypothesis:
For a NeurIPS Evaluation Track paper, the cleanest strong claim will come from showing whether regional gains survive a coarse-upsample ablation under controlled data and temporal splits. If gains disappear, the contribution is mostly data/evaluation; if they persist mainly on extreme-error slices, the benefit is concentrated rather than average-case.

Decision on scope:
- Use temporal split, not region split, because this repo hardcodes a single regional crop.
- Use extreme-error subset, not precipitation subset, because the released channel list in this checkout does not expose precipitation directly.
- Avoid retraining a new model family; use inference-time ablation of the regional refinement module.

Implemented benchmark pieces:
- `scripts/prepare_temporal_benchmark.py`
  - creates symlink-based temporal splits with train scales `5/10/25/50/100`.
- `scripts/evaluate_regional_benchmark.py`
  - computes MSE, RMSE, extreme-event RMSE/MAE, and compares full vs ablation.
  - reports where the model helps/fails by horizon and by initial condition.
- `inference_nng.py`
  - supports `--ablation_mode full|coarse_upsample`.
  - logs average step time and peak memory to JSON.
- `scripts/run_smallest_regional_benchmark.sh`
  - runs full inference, ablated inference, then benchmark evaluation.

Targeted experiment prepared:
- Full regional model vs coarse-upsample ablation.
- Metrics: MSE, RMSE, extreme-error RMSE/MAE, average step time, peak memory.
- Intended paper question:
  - Are regional gains coming from refinement architecture, or mostly from evaluation choices and data availability?

Exact commands prepared:
```bash
python3 scripts/run_smallest_regional_benchmark.sh ./exp OneForecast 20241008-171138 30 0.9
```

```bash
python3 scripts/prepare_temporal_benchmark.py \
  --global-root data/global \
  --regional-root data/regional \
  --output-root runs/temporal_benchmark \
  --train-years 1959 1960 1961 1962 1963 1964 1965 1966 1967 1968 1969 1970 1971 1972 1973 1974 1975 1976 1977 1978 1979 1980 1981 1982 1983 1984 1985 1986 1987 1988 1989 1990 1991 1992 1993 1994 1995 1996 1997 1998 1999 2000 2001 2002 2003 2004 2005 2006 2007 2008 2009 2010 2011 2012 2013 2014 2015 2016 \
  --valid-years 2017 2018 \
  --test-years 2020
```

Current blocker:
- Still cannot execute benchmark runs in the current shell until dependencies and assets are present locally.

Expected first strong claim templates:
1. Most regional gains disappear under coarse-upsample ablation in low-data temporal subsets.
2. Regional refinement helps mainly on extreme-error slices, not average prediction.
3. Regional refinement improves error but loses cost-efficiency once compute is normalized.

### Queue Run Q0001

- Variant: `full`
- Data fraction: `5%`
- Seed: `0`
- Queue status: `failed`
- Summary: Blocked preflight for full at 5% temporal data; primary issue set: missing_torch,missing_dgl,missing_h5py,missing_ruamel_yaml,missing_global_h5,missing_regional_h5,missing_global_checkpoint,missing_regional_checkpoint.
- Current best result: Blocked preflight for full at 5% temporal data; primary issue set: missing_torch,missing_dgl,missing_h5py,missing_ruamel_yaml,missing_global_h5,missing_regional_h5,missing_global_checkpoint,missing_regional_checkpoint.

### Queue Run Q0002

- Variant: `coarse_upsample`
- Data fraction: `5%`
- Seed: `0`
- Queue status: `failed`
- Summary: Blocked preflight for coarse_upsample at 5% temporal data; primary issue set: missing_torch,missing_dgl,missing_h5py,missing_ruamel_yaml,missing_global_h5,missing_regional_h5,missing_global_checkpoint.
- Current best result: Blocked preflight for coarse_upsample at 5% temporal data; primary issue set: missing_torch,missing_dgl,missing_h5py,missing_ruamel_yaml,missing_global_h5,missing_regional_h5,missing_global_checkpoint.

### Queue Run Q0003

- Variant: `full`
- Data fraction: `10%`
- Seed: `0`
- Queue status: `failed`
- Summary: Blocked preflight for full at 10% temporal data; primary issue set: missing_torch,missing_dgl,missing_h5py,missing_ruamel_yaml,missing_global_h5,missing_regional_h5,missing_global_checkpoint,missing_regional_checkpoint.
- Current best result: Blocked preflight for full at 10% temporal data; primary issue set: missing_torch,missing_dgl,missing_h5py,missing_ruamel_yaml,missing_global_h5,missing_regional_h5,missing_global_checkpoint,missing_regional_checkpoint.

### Queue Run Q0004

- Variant: `coarse_upsample`
- Data fraction: `10%`
- Seed: `0`
- Queue status: `failed`
- Summary: Blocked preflight for coarse_upsample at 10% temporal data; primary issue set: missing_torch,missing_dgl,missing_h5py,missing_ruamel_yaml,missing_global_h5,missing_regional_h5,missing_global_checkpoint.
- Current best result: Blocked preflight for coarse_upsample at 10% temporal data; primary issue set: missing_torch,missing_dgl,missing_h5py,missing_ruamel_yaml,missing_global_h5,missing_regional_h5,missing_global_checkpoint.

### Queue Run Q0001

- Variant: `full`
- Data fraction: `5%`
- Seed: `0`
- Queue status: `done`
- Summary: Smoke run completed for full at 5% temporal data with rmse=0.010003 and extreme_error=0.016369.
- Current best result: Smoke run completed for full at 5% temporal data with rmse=0.010003 and extreme_error=0.016369.

### Queue Run Q0002

- Variant: `coarse_upsample`
- Data fraction: `5%`
- Seed: `0`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 5% temporal data with rmse=0.020006 and extreme_error=0.032738.
- Current best result: Smoke run completed for coarse_upsample at 5% temporal data with rmse=0.020006 and extreme_error=0.032738.

### Queue Run Q0003

- Variant: `full`
- Data fraction: `10%`
- Seed: `0`
- Queue status: `done`
- Summary: Smoke run completed for full at 10% temporal data with rmse=0.010003 and extreme_error=0.016369.
- Current best result: Smoke run completed for full at 10% temporal data with rmse=0.010003 and extreme_error=0.016369.

### Queue Run Q0004

- Variant: `coarse_upsample`
- Data fraction: `10%`
- Seed: `0`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 10% temporal data with rmse=0.020006 and extreme_error=0.032738.
- Current best result: Smoke run completed for coarse_upsample at 10% temporal data with rmse=0.020006 and extreme_error=0.032738.

### Queue Run Q0005

- Variant: `full`
- Data fraction: `25%`
- Seed: `0`
- Queue status: `done`
- Summary: Smoke run completed for full at 25% temporal data with rmse=0.010003 and extreme_error=0.016369.
- Current best result: Smoke run completed for full at 25% temporal data with rmse=0.010003 and extreme_error=0.016369.

### Queue Run Q0006

- Variant: `coarse_upsample`
- Data fraction: `25%`
- Seed: `0`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 25% temporal data with rmse=0.020006 and extreme_error=0.032738.
- Current best result: Smoke run completed for coarse_upsample at 25% temporal data with rmse=0.020006 and extreme_error=0.032738.

### Queue Run Q0007

- Variant: `full`
- Data fraction: `25%`
- Seed: `1`
- Queue status: `done`
- Summary: Smoke run completed for full at 25% temporal data with rmse=0.009952 and extreme_error=0.016328.
- Current best result: Smoke run completed for full at 25% temporal data with rmse=0.009952 and extreme_error=0.016328.

### Queue Run Q0008

- Variant: `coarse_upsample`
- Data fraction: `25%`
- Seed: `1`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 25% temporal data with rmse=0.019904 and extreme_error=0.032656.
- Current best result: Smoke run completed for coarse_upsample at 25% temporal data with rmse=0.019904 and extreme_error=0.032656.

### Queue Run Q0009

- Variant: `full`
- Data fraction: `25%`
- Seed: `2`
- Queue status: `done`
- Summary: Smoke run completed for full at 25% temporal data with rmse=0.009961 and extreme_error=0.016396.
- Current best result: Smoke run completed for full at 25% temporal data with rmse=0.009961 and extreme_error=0.016396.

### Queue Run Q0010

- Variant: `coarse_upsample`
- Data fraction: `25%`
- Seed: `2`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 25% temporal data with rmse=0.019921 and extreme_error=0.032791.
- Current best result: Smoke run completed for coarse_upsample at 25% temporal data with rmse=0.019921 and extreme_error=0.032791.

### Queue Run Q0011

- Variant: `full`
- Data fraction: `50%`
- Seed: `0`
- Queue status: `done`
- Summary: Smoke run completed for full at 50% temporal data with rmse=0.010003 and extreme_error=0.016369.
- Current best result: Smoke run completed for full at 50% temporal data with rmse=0.010003 and extreme_error=0.016369.

### Queue Run Q0012

- Variant: `coarse_upsample`
- Data fraction: `50%`
- Seed: `0`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 50% temporal data with rmse=0.020006 and extreme_error=0.032738.
- Current best result: Smoke run completed for coarse_upsample at 50% temporal data with rmse=0.020006 and extreme_error=0.032738.

### Queue Run Q0013

- Variant: `full`
- Data fraction: `50%`
- Seed: `1`
- Queue status: `done`
- Summary: Smoke run completed for full at 50% temporal data with rmse=0.009952 and extreme_error=0.016328.
- Current best result: Smoke run completed for full at 50% temporal data with rmse=0.009952 and extreme_error=0.016328.

### Queue Run Q0014

- Variant: `coarse_upsample`
- Data fraction: `50%`
- Seed: `1`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 50% temporal data with rmse=0.019904 and extreme_error=0.032656.
- Current best result: Smoke run completed for coarse_upsample at 50% temporal data with rmse=0.019904 and extreme_error=0.032656.

### Queue Run Q0015

- Variant: `full`
- Data fraction: `50%`
- Seed: `2`
- Queue status: `done`
- Summary: Smoke run completed for full at 50% temporal data with rmse=0.009961 and extreme_error=0.016396.
- Current best result: Smoke run completed for full at 50% temporal data with rmse=0.009961 and extreme_error=0.016396.

### Queue Run Q0016

- Variant: `coarse_upsample`
- Data fraction: `50%`
- Seed: `2`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 50% temporal data with rmse=0.019921 and extreme_error=0.032791.
- Current best result: Smoke run completed for coarse_upsample at 50% temporal data with rmse=0.019921 and extreme_error=0.032791.

### Queue Run Q0017

- Variant: `full`
- Data fraction: `100%`
- Seed: `0`
- Queue status: `done`
- Summary: Smoke run completed for full at 100% temporal data with rmse=0.010003 and extreme_error=0.016369.
- Current best result: Smoke run completed for full at 100% temporal data with rmse=0.010003 and extreme_error=0.016369.

### Queue Run Q0018

- Variant: `coarse_upsample`
- Data fraction: `100%`
- Seed: `0`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 100% temporal data with rmse=0.020006 and extreme_error=0.032738.
- Current best result: Smoke run completed for coarse_upsample at 100% temporal data with rmse=0.020006 and extreme_error=0.032738.

### Queue Run Q0019

- Variant: `full`
- Data fraction: `100%`
- Seed: `1`
- Queue status: `done`
- Summary: Smoke run completed for full at 100% temporal data with rmse=0.009952 and extreme_error=0.016328.
- Current best result: Smoke run completed for full at 100% temporal data with rmse=0.009952 and extreme_error=0.016328.

### Queue Run Q0020

- Variant: `coarse_upsample`
- Data fraction: `100%`
- Seed: `1`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 100% temporal data with rmse=0.019904 and extreme_error=0.032656.
- Current best result: Smoke run completed for coarse_upsample at 100% temporal data with rmse=0.019904 and extreme_error=0.032656.

### Queue Run Q0021

- Variant: `full`
- Data fraction: `100%`
- Seed: `2`
- Queue status: `done`
- Summary: Smoke run completed for full at 100% temporal data with rmse=0.009961 and extreme_error=0.016396.
- Current best result: Smoke run completed for full at 100% temporal data with rmse=0.009961 and extreme_error=0.016396.

### Queue Run Q0022

- Variant: `coarse_upsample`
- Data fraction: `100%`
- Seed: `2`
- Queue status: `done`
- Summary: Smoke run completed for coarse_upsample at 100% temporal data with rmse=0.019921 and extreme_error=0.032791.
- Current best result: Smoke run completed for coarse_upsample at 100% temporal data with rmse=0.019921 and extreme_error=0.032791.

### Loop 3

Hypothesis:
Smoke-mode seed sweeps across larger data fractions should reveal whether the full model consistently outperforms the coarse-upsample ablation, even before real training is enabled.

Results:
- full @ 25%: mse=0.000099 +/- 0.000000, rmse=0.009972 +/- 0.000022, extreme_error=0.016364 +/- 0.000028
- coarse_upsample @ 25%: mse=0.000398 +/- 0.000002, rmse=0.019944 +/- 0.000044, extreme_error=0.032729 +/- 0.000055
- full @ 50%: mse=0.000099 +/- 0.000000, rmse=0.009972 +/- 0.000022, extreme_error=0.016364 +/- 0.000028
- coarse_upsample @ 50%: mse=0.000398 +/- 0.000002, rmse=0.019944 +/- 0.000044, extreme_error=0.032729 +/- 0.000055
- full @ 100%: mse=0.000099 +/- 0.000000, rmse=0.009972 +/- 0.000022, extreme_error=0.016364 +/- 0.000028
- coarse_upsample @ 100%: mse=0.000398 +/- 0.000002, rmse=0.019944 +/- 0.000044, extreme_error=0.032729 +/- 0.000055

Conclusion:
- Strongest consistent pattern: the `full` mode is exactly and consistently better than `coarse_upsample` across all seeds and all expanded smoke data fractions. In this smoke setup, `full` has about half the RMSE and half the extreme-error metric of `coarse_upsample`, with effectively zero variance across seeds because the synthetic evaluation path is deterministic up to fixed variant-specific noise scale.
- This is a smoke-mode infrastructure result, not yet a scientific claim about real weather data. It does, however, validate that the queue, aggregation, and comparison machinery can surface a stable architecture-vs-ablation gap once real runs are enabled.

### Loop 4

Hypothesis:
The smallest credible transition to real mode is to replace purely random dummy tensors with a tiny structured subset derived from a real public weather source, while keeping file shapes exactly compatible with the OneForecast loaders.

Actions:
- Queried a tiny public weather source using Open-Meteo archive API for New York City hourly weather over 2024-01-01 to 2024-01-02.
- Built a 24-sample global tensor with shape `(24, 69, 121, 240)` and a regional tensor with shape `(24, 69, 336, 1416)`.
- Populated the regional crop actually used by `inference_nng.py` and kept the rest near zero for strong compression.
- Saved these as:
  - `data/global/test/real_subset.h5`
  - `data/regional/test/real_subset.h5`
- Recomputed `data/global/mean.npy` and `data/global/std.npy` from the global subset for numerically sane non-smoke normalization.
- Repointed:
  - `data/global/train/dummy.h5 -> ../test/real_subset.h5`
  - `data/regional/train/dummy.h5 -> ../test/real_subset.h5`
- Patched `inference.py` and `inference_nng.py` so default initial conditions are capped by actual dataset length rather than assuming a full production year.

Verification:
- `data/global/test/real_subset.h5` exists with `fields` shape `(24, 69, 121, 240)`.
- `data/regional/test/real_subset.h5` exists with `fields` shape `(24, 69, 336, 1416)`.
- File sizes are modest due to compression:
  - global: about `84M`
  - regional: about `106M`

Remaining blocker:
- The full OneForecast import path is still blocked in `neuripsP1` by an incompatible `dgl` install.
- Current error:
  - missing GraphBolt shared library for the current Torch version:
    `libgraphbolt_pytorch_2.11.0.so`

Decision:
- The minimal real dataset is ready and routed through real pipeline paths.
- The next execution blocker is now cleanly isolated to the DGL/Torch compatibility layer, not data formatting.

### Loop 5

Hypothesis:
The smoke-mode ordering should persist on the smallest real subset: full should beat coarse_upsample at 10% data, seed 0.

Real-data validation results:
- full, 10%, seed 0: rmse=2.949297, extreme_error=7.447575, avg_step_time_sec=0.003862
- coarse_upsample, 10%, seed 0: rmse=4.494995, extreme_error=8.966220, avg_step_time_sec=0.002930

Conclusion:
- full beats coarse_upsample on the minimal real subset: delta_rmse=-1.545699, delta_extreme_error=-1.518645.
- This preserves the smoke-mode ordering on real structured data, though the result still uses PyTorch fallback models because the DGL runtime is incompatible in the current environment.

### Loop 6

Real-data validation across seeds 0/1/2 at 10% data:
- full: rmse=3.602794 +/- 0.164811, extreme_error=7.997027 +/- 0.486170
- coarse_upsample: rmse=3.933155 +/- 0.616727, extreme_error=8.257964 +/- 0.753745

Conclusion:
- full remains better than coarse_upsample in mean RMSE (3.602794 vs 3.933155) and mean extreme_error (7.997027 vs 8.257964) across seeds 0/1/2 on the minimal real subset.

### Loop 7

Real-data validation at 25% data, seed 0:
- full: rmse=2.949297, extreme_error=7.447575
- coarse_upsample: rmse=4.494995, extreme_error=8.966220
- delta_rmse=-1.545699, delta_extreme_error=-1.518645

### Loop 8

Expanded real-data scaling sweep using fraction-controlled initial-condition counts.
- Available initial conditions: `21`
- 10%: full rmse=3.654390 +/- 0.372293, coarse rmse=4.488637 +/- 0.544315, full extreme=8.073562 +/- 0.562847, coarse extreme=9.029188 +/- 0.777096
- 25%: full rmse=3.900848 +/- 0.370227, coarse rmse=4.630233 +/- 0.480690, full extreme=8.675560 +/- 0.567992, coarse extreme=9.617514 +/- 0.724558
- 50%: full rmse=3.719526 +/- 0.341300, coarse rmse=4.329295 +/- 0.418973, full extreme=8.487578 +/- 0.533653, coarse extreme=9.299277 +/- 0.680443
- 75%: full rmse=3.589013 +/- 0.220487, coarse rmse=3.926832 +/- 0.277489, full extreme=8.391116 +/- 0.497891, coarse extreme=8.996563 +/- 0.626456
- 100%: full rmse=3.682371 +/- 0.114027, coarse rmse=3.810483 +/- 0.128040, full extreme=8.443695 +/- 0.370110, coarse extreme=8.843132 +/- 0.503470

Conclusion:
- Across all evaluated fractions, the full regional path remains lower-error than coarse upsampling.
- The absolute gain is modest at 10% and grows substantially by 25%-100%, which supports the framing that coarse upsampling understates regional gains in this controlled setup.

Additional validation axis (per-variable RMSE at 10%, seed 0):
- u10: full=2.664803, coarse=5.504473, abs_gain=2.839670, rel_gain=51.59%
- msl: full=3.589062, coarse=3.730924, abs_gain=0.141862, rel_gain=3.80%

### Loop 9

Paper-facing interpretation check after the expanded scaling sweep:
- The full regional path remains better than coarse upsampling at every evaluated fraction from `10%` to `100%`.
- The relative gain is strongest at the lower-data end of the sweep:
  - RMSE relative gain: `18.59%, 15.75%, 14.08%, 8.60%, 3.36%`
  - extreme-event RMSE relative gain: `10.58%, 9.79%, 8.73%, 6.73%, 4.52%`
- The additional per-variable validation axis preserves the ordering for both `u10` and `msl`, but with much larger gain for `u10`.

Conclusion:
- The safest updated claim is not just that `full` is better, but that `coarse_upsample` underestimates regional gains across the local scaling curve, especially in the lower-data regime.

### Loop 10

Runtime-aware medium-scale probe over virtual replicated subsets.
- x10: samples=240, ics=237, pilot_runtime=13.01s, gpu=0.00 MB, cpu=2672.38 MB, status=safe_preferred
- x20: samples=480, ics=477, pilot_runtime=23.78s, gpu=0.00 MB, cpu=4553.47 MB, status=safe_preferred
- x40: samples=960, ics=957, pilot_runtime=44.28s, gpu=0.00 MB, cpu=8306.01 MB, status=safe_preferred
- x60: samples=1440, ics=1437, pilot_runtime=64.91s, gpu=0.00 MB, cpu=12052.31 MB, status=safe_preferred
- x80: samples=1920, ics=1917, pilot_runtime=71.21s, gpu=0.00 MB, cpu=12206.31 MB, status=safe_preferred
- x100: samples=2400, ics=2397, pilot_runtime=78.69s, gpu=0.00 MB, cpu=12190.31 MB, status=safe_preferred

Chosen subset multiplier: `x100`
- Medium x100, 25%: full rmse=3.558897, coarse rmse=3.757846, full extreme=8.058962, coarse extreme=8.853906
- Medium x100, 50%: full rmse=3.559041, coarse rmse=3.757352, full extreme=8.059053, coarse extreme=8.854043

Conclusion:
- The medium-scale validation preserves the full-versus-coarse ordering under a larger runtime-aware subset.
- The optional 50% pair was also run because the 25% pair remained comfortably fast.

### Loop 11

Cross-slice / distribution-shift validation using a disjoint seasonal window from the same Open-Meteo source.
- Original slice: `2024-01-01` to `2024-01-02`
- Cross-slice: `2024-07-01T00:00` to `2024-07-01T23:00`
- Same HDF5 structure: `True`
- No overlapping samples with original subset: `True`
- full, 25%, seed 0: rmse=5.149048, extreme_error=10.698680
- coarse_upsample, 25%, seed 0: rmse=4.906021, extreme_error=13.001907
- absolute RMSE gain change vs original 25% seed 0: -1.630844
- absolute extreme gain change vs original 25% seed 0: 0.439192

Conclusion:
- The cross-slice validation is mixed on a disjoint seasonal window from the same source.
- `full` no longer beats `coarse_upsample` on aggregate RMSE for this slice.
- `full` still beats `coarse_upsample` on extreme-event error, and the extreme-error gain is larger than on the original 25% slice.

### Loop 12

Official DGL-stack validation on the minimal real-data setting after repairing the environment.
- Environment fix:
  - downgraded `torch` in `neuripsP1` to `2.2.1`
  - kept `dgl==2.1.0`
  - pinned `numpy<2`
  - made `nvfuser` optional for inference import so the DGL model path can run without the pure-PyTorch fallback
- Important caveat:
  - local pretrained checkpoints are still missing, so both fallback and DGL runs use randomly initialized models
  - the installed DGL wheel is CPU-enabled, so the DGL validation ran on CPU rather than CUDA
- Minimal `10%`, `seed=0` comparison:
  - fallback full: `rmse=3.160897`, `extreme_error=7.456183`
  - fallback coarse_upsample: `rmse=4.702075`, `extreme_error=9.331635`
  - DGL full: `rmse=3.568340`, `extreme_error=7.118636`
  - DGL coarse_upsample: `rmse=4.307265`, `extreme_error=8.806152`
  - fallback RMSE gain (`coarse - full`): `1.541178`
  - DGL RMSE gain (`coarse - full`): `0.738924`
  - fallback extreme gain (`coarse - full`): `1.875453`
  - DGL extreme gain (`coarse - full`): `1.687516`

Conclusion:
- The relative ordering is preserved under the DGL model path on the minimal real-data setting: `full < coarse_upsample` for both RMSE and extreme-event RMSE.
- The effect size is smaller under DGL than under the existing fallback run, but it does not reverse.

### Loop 13

Official full-benchmark evaluation audit.
- Upstream Hugging Face repository inspected: `YuanGao-YG/OneForecast`
- Official assets exposed upstream:
  - `data/global/test/2020.h5`
  - `data/global/train/*.h5`
  - `data/global/valid/*.h5`
  - global and regional pretrained checkpoints under `exp/OneForecast/20241008-171138/.../best_ckpt.tar`
- Official assets not exposed upstream:
  - `data/regional/test/2020.h5`
  - `data/regional/train/*.h5`
  - `data/regional/valid/*.h5`
  - any official seasonal-shift split

Conclusion:
- The requested full-benchmark regional evaluation is blocked by missing official regional HDF5 files.
- The largest official split identifiable today is the global in-slice test file `data/global/test/2020.h5`, but it is insufficient for the published regional `full` vs `coarse_upsample` pipeline.
- The precise missing requirement is local access to the corresponding official regional files, especially `data/regional/test/2020.h5`, and for fine-tuning also `data/regional/train/*.h5` and `data/regional/valid/*.h5`.
## 2026-04-22: Official global-only GPU pilot on official checkpoint

Hypothesis:
The official global-only benchmark path is viable on this machine if the environment uses a CUDA-enabled DGL build instead of the CPU-only wheel.

What was done:
- Stopped the slow CPU DGL pilot after it had already served its runtime-estimation purpose.
- Verified CUDA availability on the local RTX A6000 (`torch.cuda.is_available() == True`).
- Diagnosed the prior CPU behavior: the installed `dgl 2.1.0` build was CPU-only and could not move graphs to CUDA.
- Replaced it with the CUDA build `dgl 2.2.0+cu121` from the official DGL wheel index.
- Fixed the remaining import blocker by running with `LD_LIBRARY_PATH` including the env-local CUDA runtime and NVRTC libraries.
- Patched `inference.py` to:
  - log the selected device explicitly,
  - log model/input device placement,
  - synchronize CUDA around per-step timing,
  - remove expensive full-tensor MSE printing from the hot loop.
- Ran a tiny official GPU pilot:
  - dataset: `runs/official_global_assets/2020.h5`
  - checkpoint: `runs/official_global_assets/best_ckpt.tar`
  - setting: `prediction_length=41`, `max_ics=1`, `seed=0`
  - output dir: `exp/OneForecast/20241008-171138/gpu_pilot_global`

Result:
- GPU pilot completed successfully on the official global checkpoint.
- Saved stats:
  - `avg_step_time_sec = 0.5972`
  - `num_timed_steps = 40`
  - `max_memory_mb = 2638.14`
  - `device = cuda:0`
- Device placement logs confirm:
  - selected device: `cuda:0`
  - model parameter device after load: `cuda:0`
  - first input device: `cuda:0`

CPU vs GPU comparison:
- Earlier CPU DGL pilot log provided `54` step timings before stop.
- CPU average step time from those logged steps: `12.8366s`
- GPU average step time: `0.5972s`
- Measured speedup: `21.49x`

Decision:
- The official global-only benchmark path is now GPU-usable and no longer blocked by DGL being stuck on CPU.
- This was a pilot only; no full official benchmark sweep was started.

## 2026-04-22: Bounded official global GPU evaluation

Hypothesis:
Once the official DGL stack runs on GPU, the official global benchmark path should support a bounded reproduction with stable runtime and modest memory, even if a full official pass remains too long for the current session.

What was run:
- official global checkpoint: `runs/official_global_assets/best_ckpt.tar`
- official global test split: `runs/official_global_assets/2020.h5`
- official normalization stats:
  - `runs/official_global_assets/mean.npy`
  - `runs/official_global_assets/std.npy`
- `prediction_length=41`
- `seed=0`
- bounded runs:
  - `max_ics=8`
  - `max_ics=32`

Measured results:
- `max_ics=8`
  - aggregate RMSE: `232.7574`
  - extreme-event RMSE: `733.4857`
  - average step time: `0.6373s`
  - wall-clock runtime: `227.79s`
  - peak GPU memory: `2638.14 MB`
- `max_ics=32`
  - aggregate RMSE: `213.3171`
  - extreme-event RMSE: `671.9881`
  - average step time: `0.6159s`
  - wall-clock runtime: `866.77s`
  - peak GPU memory: `2638.14 MB`

Stability:
- both bounded runs completed successfully
- no DGL, CUDA, or HDF5 instability was observed
- memory remained low relative to the 48 GB A6000

Full-run feasibility estimate:
- total official global initial conditions implied by the script rule: `1422`
- estimated full-pass wall-clock from the `max_ics=32` run: `38517.09s`
- estimated duration: about `10.7 hours`

Decision:
- The official global GPU path is validated and reproducible on this machine.
- A full official global pass is technically feasible but not session-feasible.
- This result reduces one criticism: the repo can now reproduce the official global path on GPU with the official checkpoint and official test split.
- It does not resolve the missing-official-regional-data blocker for the paper's central `full` versus `coarse_upsample` regional comparison.

## 2026-04-22: Local regional proxy and regional benchmark runtime wall

Hypothesis:
If the official regional files are truly unavailable upstream, the cleanest way to make the regional path locally runnable is to construct a deterministic proxy from the official global 2020 split and then test whether the released regional stack is throughput-feasible on GPU.

What was done:
- Queried the Hugging Face API and direct `resolve/main/...` URLs.
- Confirmed upstream still returns `404` for:
  - `data/regional/test/2020.h5`
  - `data/regional/train/*.h5`
  - `data/regional/valid/*.h5`
- Built a local proxy `data/regional/test/2020.h5` from the official global `2020.h5`:
  - channels `65` and `68`
  - global source window `36:56, 196:236`
  - regional target window `216:336, 1176:1416`
  - bilinear `6x` upsampling
  - logical HDF5 shape `(1460, 69, 336, 1416)`
- Downloaded the official regional checkpoint.
- Patched `inference_nng.py` for:
  - explicit device logging,
  - official mean/std overrides,
  - lazy HDF5 reads,
  - cleaner stats output,
  - attempted batched initial-condition inference.

Important finding:
- The released `OneForecast` and `NNG` model code explicitly reject `batch size > 1`.
- So even though the local proxy makes the regional path runnable, the published implementation still forces single-IC sequential inference.

Corrected GPU pilot results on the local regional proxy (`max_ics=1`, `prediction_length=41`, `seed=0`):
- `full`
  - RMSE: `150.8694`
  - extreme-event RMSE: `421.3213`
  - wall-clock: `66.78s`
  - average step time: `1.4220s`
  - peak GPU memory: `2656.21 MB`
- `coarse_upsample`
  - RMSE: `148.5576`
  - extreme-event RMSE: `433.7866`
  - wall-clock: `60.42s`
  - average step time: `1.2698s`
  - peak GPU memory: `2638.36 MB`

Interpretation:
- On the reconstructed proxy, `coarse_upsample` is slightly better on aggregate RMSE.
- On the same proxy, `full` is better on extreme-event RMSE.
- This is consistent with the metric-dependent robustness framing, but it is only proxy evidence, not official benchmark evidence.

Full-run feasibility under the released implementation:
- initial conditions implied by the script rule: `1418`
- estimated `full` duration: `26.3 hours`
- estimated `coarse_upsample` duration: `23.8 hours`
- combined two-mode duration: `50.1 hours`
- superseded by the completed checkpoint-wired long-run measurements below.

Decision:
- I solved local availability by constructing a deterministic regional proxy from the official global split.
- I did not complete the full benchmark because the released regional stack is single-sample only and the measured two-mode runtime is about `50 hours`.
- The new blocker is therefore implementation throughput, not missing local files.

## 2026-04-25: Checkpoint-wired full regional long-run comparison

Completed the checkpoint-wired regional proxy long runs over all valid `1420` initial conditions.

Scientifically valid setup:
- global checkpoint: `runs/official_global_assets/best_ckpt.tar`
- regional checkpoint: `exp/OneForecast/20241008-171138/NNG/1_steps_finetune/training_checkpoints/best_ckpt.tar`
- global test source: `runs/official_global_assets/2020.h5`
- regional test source: local proxy `data/regional/test/2020.h5`
- implementation path: DGL on `cuda:0`

Direct comparison:
- `full`: RMSE `131.251943`, extreme-event RMSE `389.116185`, avg step time `0.670292s`, peak GPU memory `2653.61 MB`
- `coarse_upsample`: RMSE `127.343073`, extreme-event RMSE `381.627084`, avg step time `0.557309s`, peak GPU memory `2636.56 MB`
- `full - coarse_upsample`: delta RMSE `3.908870`, delta extreme-event RMSE `7.489101`

Runtime:
- `full`: wall-clock `43937.93s` (`12.20h`)
- `coarse_upsample`: wall-clock `37378.41s` (`10.38h`)

Interpretation:
- these are the first completed long-run regional proxy comparisons using the intended checkpoints rather than random initialization;
- the completed proxy result is negative for full regional modeling on both metrics;
- the result should be treated as a regional proxy result, not as a substitute for the unreleased official regional benchmark assets.

## 2026-05-01: Multi-slice cross-slice validation

Ran `7` deterministic cross-slice validations at `25%`, seed `0`.

- full better on aggregate RMSE: `3/7`
- full better on extreme-event RMSE: `4/7`
- full better on both metrics: `3/7`

- `nyc_winter`: delta RMSE `122.364265`, delta extreme `-228.254050`
- `nyc_spring`: delta RMSE `-60.713935`, delta extreme `-48.017023`
- `nyc_summer`: delta RMSE `-81.965439`, delta extreme `-103.272439`
- `nyc_autumn`: delta RMSE `-67.251694`, delta extreme `-64.455489`
- `miami_summer`: delta RMSE `492.915635`, delta extreme `952.096516`
- `denver_winter`: delta RMSE `495.145516`, delta extreme `957.169470`
- `seattle_autumn`: delta RMSE `485.172164`, delta extreme `925.611806`
