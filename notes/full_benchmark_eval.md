## Full-benchmark evaluation status

Date: 2026-04-22

### Goal

Run the largest official benchmark evaluation available from the upstream OneForecast release on:

- the official in-slice test split
- a seasonal-shift split
- `full` vs `coarse_upsample`
- aggregate RMSE and extreme-event RMSE

### What is available upstream

From the Hugging Face repository `YuanGao-YG/OneForecast`:

- available:
  - `data/global/test/2020.h5`
  - `data/global/train/*.h5`
  - `data/global/valid/*.h5`
  - `exp/OneForecast/20241008-171138/training_checkpoints/best_ckpt.tar`
  - `exp/OneForecast/20241008-171138/NNG/1_steps_finetune/training_checkpoints/best_ckpt.tar`
  - `exp/OneForecast/20241008-171138/60_steps_finetune/training_checkpoints/best_ckpt.tar`
- not available in the published file listing:
  - `data/regional/test/2020.h5`
  - any `data/regional/train/*.h5`
  - any `data/regional/valid/*.h5`

### Why this blocks the requested evaluation

The regional pipeline in [inference_nng.py](/home2/neurips26/paper1_benchmark/inference_nng.py) and [my_utils/data_loader_nng.py](/home2/neurips26/paper1_benchmark/my_utils/data_loader_nng.py) requires both:

- a global HDF5 file under `data/global/...`
- a regional HDF5 file under `data/regional/...`

The `full` and `coarse_upsample` comparison is implemented in the regional inference path, so the official global test split alone is insufficient. Without the official regional benchmark HDF5 files, we cannot run the requested full-benchmark regional comparison under the published pipeline.

### Largest official split identifiable today

The largest official split that can be identified directly from the upstream release is:

- global in-slice test split: `data/global/test/2020.h5` (`23.5 GB`)

However, this is not runnable for the requested regional `full` vs `coarse_upsample` benchmark because the corresponding official regional test HDF5 file is not published alongside it.

### Seasonal-shift split status

No official seasonal-shift split is exposed in the published upstream file listing. The only shift evaluation currently available in this local repo remains the previously constructed disjoint same-source cross-slice subset.

### Status

Blocked for official full-benchmark regional evaluation.

### Exact fix needed

To proceed with the requested benchmark exactly as specified, we need local access to the corresponding official regional HDF5 files, at minimum:

- `data/regional/test/2020.h5`

To support the optional minimal fine-tuning comparison, we would additionally need local access to:

- `data/regional/train/*.h5`
- `data/regional/valid/*.h5`

Once those official regional HDF5 files are available locally, the existing regional evaluation scripts can be reused without expanding scope.

## 2026-05-01: Completed checkpoint-wired official-DGL regional proxy long run

The exact official regional benchmark remains blocked by missing upstream regional HDF5 assets, but the local deterministic regional proxy has now been run end-to-end under the official DGL path with checkpoints.

Configuration:

- global checkpoint: `runs/official_global_assets/best_ckpt.tar`
- regional checkpoint: `exp/OneForecast/20241008-171138/NNG/1_steps_finetune/training_checkpoints/best_ckpt.tar`
- global test source: `runs/official_global_assets/2020.h5`
- regional test source: local proxy `data/regional/test/2020.h5`
- DGL/CUDA verification: `dgl 2.2.0+cu121`, `NVIDIA RTX A6000`

Accuracy outcome:

- `full`: `1420` initial conditions, RMSE `131.251943`, extreme-event RMSE `389.116185`
- `coarse_upsample`: `1420` initial conditions, RMSE `127.343073`, extreme-event RMSE `381.627084`
- `full - coarse_upsample`: delta RMSE `+3.908870`, delta extreme-event RMSE `+7.489101`

Runtime outcome:

- `full`: wall-clock `43937.93s` (`12.20h`), average step time `0.670292s`, peak GPU memory `2653.61 MB`
- `coarse_upsample`: wall-clock `37378.41s` (`10.38h`), average step time `0.557309s`, peak GPU memory `2636.56 MB`

Interpretation:

- The official-DGL regional path is executable end-to-end with checkpoints on the local proxy.
- The completed proxy result is negative for the full regional path on both metrics.
- This result should be used to constrain claims, not to claim an official regional benchmark verdict.
## 2026-04-22: Official global-only GPU pilot

We validated that the official global checkpoint can run on the official global 2020 test file on this machine using the DGL model path on GPU.

Environment diagnosis:
- CUDA is available on the local `NVIDIA RTX A6000`.
- The earlier slow run used a CPU-only DGL build.
- Installing `dgl 2.2.0+cu121` and exposing the env-local CUDA runtime libraries via `LD_LIBRARY_PATH` enabled GPU DGL execution.

Pilot configuration:
- checkpoint: `runs/official_global_assets/best_ckpt.tar`
- test file: `runs/official_global_assets/2020.h5`
- `prediction_length=41`
- `max_ics=1`
- `seed=0`

Pilot outcome:
- completed successfully
- average step time: `0.5972s`
- peak GPU memory: `2638.14 MB`
- device logged by the runner: `cuda:0`

Comparison against the earlier CPU DGL pilot:
- CPU average step time from logged steps before stop: `12.8366s`
- GPU average step time: `0.5972s`
- measured speedup: `21.49x`

Interpretation:
- The official global-only evaluation path is now practically runnable on GPU for future benchmark work.
- This note does not claim a full-benchmark result; it only establishes that the official global stack can execute efficiently on the current machine.

## 2026-04-22: Bounded official global benchmark evaluation on GPU

Using the official global checkpoint, official `2020.h5`, and official normalization statistics, we ran two bounded GPU evaluations on the upstream global benchmark path.

### Configuration

- model path: official global `OneForecast`
- checkpoint: `runs/official_global_assets/best_ckpt.tar`
- test split: `runs/official_global_assets/2020.h5`
- normalization:
  - `runs/official_global_assets/mean.npy`
  - `runs/official_global_assets/std.npy`
- `prediction_length=41`
- `seed=0`
- GPU: `NVIDIA RTX A6000`

### Bounded official results

#### `max_ics=8`

- aggregate RMSE: `232.7574`
- extreme-event RMSE: `733.4857`
- average autoregressive step time: `0.6373s`
- wall-clock runtime: `227.79s`
- peak GPU memory: `2638.14 MB`
- status: stable

#### `max_ics=32`

- aggregate RMSE: `213.3171`
- extreme-event RMSE: `671.9881`
- average autoregressive step time: `0.6159s`
- wall-clock runtime: `866.77s`
- peak GPU memory: `2638.14 MB`
- status: stable

### Feasibility estimate for a full official global pass

The official global test file has `1464` timesteps. Under the inference script's default initial-condition rule with `prediction_length=41`, this implies `1422` initial conditions for a full pass.

Using the measured `max_ics=32` wall-clock:

- runtime per initial condition: `27.09s`
- estimated full-pass wall-clock: `38517.09s`
- estimated full-pass duration: about `10.7 hours`

### Decision

- A bounded official global reproduction is feasible and now completed on GPU.
- A full official global pass is technically feasible on this machine, but not reasonable for this session because the expected runtime is about `10.7 hours`.
- This validates the official global path on GPU.
- It does **not** replace the missing official regional benchmark, because the upstream release still does not expose the corresponding official regional HDF5 files needed for `full` versus `coarse_upsample`.

### What this concern now means more precisely

The remaining concern should be read narrowly.

What is now validated by executed evidence:
- the official DGL stack runs on GPU on this machine;
- the released official global checkpoint loads and executes;
- the released official normalization statistics and released `2020.h5` test file are usable under the published inference path;
- official-stack runtime and memory behavior are measured rather than assumed.

What was already validated separately:
- under matched regional conditions, the qualitative ordering `full < coarse_upsample` is preserved across the fallback and DGL implementations;
- the main local comparison therefore does not appear to be a pure artifact of the fallback code path.

What is still missing:
- only the official regional benchmark assets themselves, especially `data/regional/test/2020.h5` and the train/valid regional HDF5 files for fine-tuning.

So the unresolved gap is best described as an \emph{official regional asset-coverage gap}, not as a general uncertainty about whether the official stack, official checkpoint, or GPU execution path work. The paper can therefore make the stronger but still honest claim that:

- the official execution path is validated globally;
- the regional ordering is validated locally under matched conditions and across implementations;
- what remains unavailable is the official regional data needed to combine those two pieces into one benchmark-complete regional reproduction.

## 2026-04-22: Local regional proxy made available

Because the upstream release still returns `404` for:
- `data/regional/test/2020.h5`
- `data/regional/train/*.h5`
- `data/regional/valid/*.h5`

we created a deterministic local proxy at:
- `data/regional/test/2020.h5`

Construction:
- source: official global `runs/official_global_assets/2020.h5`
- channels: `65` and `68`
- global source window: `36:56, 196:236`
- regional target window: `216:336, 1176:1416`
- interpolation: bilinear `20x40 -> 120x240`
- logical shape: `(1460, 69, 336, 1416)`
- unwritten channels and regions remain zero-filled and compressed in HDF5

Important scope note:
- this makes the regional benchmark locally runnable,
- but it is a reconstructed proxy, **not** a released official regional benchmark asset.

## 2026-04-22: Regional-proxy benchmark feasibility on GPU

We then ran corrected GPU pilots using:
- official global checkpoint,
- official regional checkpoint,
- official normalization stats,
- official global `2020.h5`,
- local reconstructed regional proxy `data/regional/test/2020.h5`.

Pilot results (`max_ics=1`, `prediction_length=41`, `seed=0`):

### Full
- aggregate RMSE: `150.8694`
- extreme-event RMSE: `421.3213`
- wall-clock runtime: `66.78s`
- average step time: `1.4220s`
- peak GPU memory: `2656.21 MB`

### Coarse upsample
- aggregate RMSE: `148.5576`
- extreme-event RMSE: `433.7866`
- wall-clock runtime: `60.42s`
- average step time: `1.2698s`
- peak GPU memory: `2638.36 MB`

Interpretation:
- On the reconstructed regional proxy, `coarse_upsample` is slightly better on aggregate RMSE.
- On the same proxy, `full` is better on extreme-event RMSE.
- This split is consistent with the paper's metric-dependent story, but it should not be over-interpreted because the target is reconstructed rather than officially released.

## Why the benchmark still cannot be completed in this session

The remaining blocker is now runtime, not data access:

- the local regional proxy makes the path runnable;
- the official checkpoints load and execute on GPU;
- but the released `OneForecast` and `NNG` implementations explicitly reject `batch size > 1`.

This means there is no published high-throughput inference path for the regional benchmark on this codebase.

With the measured one-IC pilot runtimes and the script-defined `1418` initial conditions:

- estimated full runtime for `full`: about `26.3 hours`
- estimated full runtime for `coarse_upsample`: about `23.8 hours`
- saved runtime/cost table:
  - `runs/runtime_cost_comparison.csv`
  - `runs/runtime_cost_comparison.json`

## 2026-04-23: Runtime / cost comparison table saved

To make the practical constraint explicit in both the artifact trail and the paper, we exported a dedicated runtime/cost comparison from the executed regional proxy pilots.

Saved files:
- `runs/runtime_cost_comparison.csv`
- `runs/runtime_cost_comparison.json`

Reported fields:
- wall-clock per initial condition
- peak GPU memory
- estimated full-run cost in hours under the script-defined `1418` initial conditions

Values:
- `full`
  - wall-clock / IC: `66.78s`
  - peak GPU memory: `2656.21 MB`
  - estimated full run: `26.30h`
- `coarse_upsample`
  - wall-clock / IC: `60.42s`
  - peak GPU memory: `2638.36 MB`
  - estimated full run: `23.80h`

Interpretation:
- GPU memory is not the limiting factor on this machine.
- The limiting factor is sequential throughput under the released batch-size-1 implementation.
- This strengthens the evaluation-track framing because the paper can now report measured cost, not just estimated difficulty.
- combined two-mode runtime: about `50.1 hours`

Decision:
- local availability is solved via the reconstructed proxy;
- benchmark-complete execution is **not** session-feasible under the released batch-1 implementation;
- completing it would require either:
  - waiting for a roughly `50 hour` sequential run, or
  - changing the published model code to support batched inference, which is a non-trivial implementation change rather than a benchmark-only action.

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

Interpretation:
- these are the first completed long-run regional proxy comparisons using the intended checkpoints rather than random initialization;
- the result should be treated as a regional proxy result, not as a substitute for the unreleased official regional benchmark assets.

## 2026-05-01: Expanded cross-slice validation

Added a multi-slice cross-validation runner:

- script: `scripts/run_multi_cross_slice_validation.py`
- summary JSON: `runs/cross_slice_multi_validation.json`
- summary CSV: `runs/cross_slice_multi_validation.csv`

Result summary:

- `7` deterministic slices at `25%`, seed `0`, prediction length `2`
- full better on aggregate RMSE: `3/7`
- full better on extreme-event RMSE: `4/7`
- full better on both metrics: `3/7`

Pattern:

- New York City seasonal slices show the strongest full-path behavior: tail RMSE improves in `4/4` seasons and aggregate RMSE improves in `3/4`.
- Out-of-location proxy slices, Miami summer, Denver winter, and Seattle autumn, favor coarse upsampling on both metrics.

Interpretation:

- This strengthens the paper by replacing a single cross-slice anecdote with a boundary map.
- It does not support universal regional superiority. It supports the narrower claim that regional-versus-coarse conclusions depend on metric and shift type.
