# WeatherBench 2 Auxiliary Pipeline

This note describes the smallest end-to-end WeatherBench 2 auxiliary check used in the paper framing. The goal is a global-only sanity check of metric sensitivity in a benchmark-complete public setting. It is not a OneForecast regional benchmark reproduction.

## Inputs

- A WeatherBench 2 `240x121` global Zarr dataset with 6-hour cadence
- Variables:
  - `10m_u_component_of_wind`
  - `mean_sea_level_pressure`

## Step 1: Convert a small slice into repository HDF5 format

```bash
python scripts/convert_weatherbench2_aux_slice.py \
  --input-zarr /path/to/wb2_240x121.zarr \
  --output-h5 data/wb2_aux/test/wb2_aux_u10_msl.h5 \
  --output-mean data/wb2_aux/mean.npy \
  --output-std data/wb2_aux/std.npy \
  --start 2020-01-01 \
  --end 2020-01-15
```

This writes:

- `data/wb2_aux/test/wb2_aux_u10_msl.h5`
- `data/wb2_aux/mean.npy`
- `data/wb2_aux/std.npy`

The HDF5 file keeps the repository `[T, C, H, W]` layout and populates only:

- channel `65` for `u10`
- channel `68` for `msl`

## Step 2: Run the auxiliary metric-sensitivity evaluation

```bash
python scripts/evaluate_weatherbench2_aux.py \
  --input-h5 data/wb2_aux/test/wb2_aux_u10_msl.h5 \
  --mean-npy data/wb2_aux/mean.npy \
  --std-npy data/wb2_aux/std.npy \
  --output-json runs/wb2_auxiliary/weatherbench2_aux_metrics.json \
  --output-csv runs/wb2_auxiliary/weatherbench2_aux_metrics.csv \
  --tail-quantile 0.9 \
  --blur-kernel 3 \
  --blur-passes 1
```

This compares two simple baselines:

- `persistence`
- `blurred_persistence`

Reported outputs include:

- aggregate RMSE
- tail-focused RMSE on the top-quantile severe points
- per-channel RMSE for `u10` and `msl`
- a boolean flag indicating whether the two metrics prefer different baselines

## Step 3: Inspect outputs

- JSON summary: `runs/wb2_auxiliary/weatherbench2_aux_metrics.json`
- CSV summary: `runs/wb2_auxiliary/weatherbench2_aux_metrics.csv`

The JSON file records the experiment configuration, tail fraction, per-model metrics, and whether a metric-sensitive divergence was observed.

## Interpretation

This auxiliary path is intentionally small. It is useful only for testing whether a metric-sensitive ranking can appear in a public benchmark-complete global setting. It should not be presented as a second benchmark campaign or as evidence about the official OneForecast regional benchmark.
