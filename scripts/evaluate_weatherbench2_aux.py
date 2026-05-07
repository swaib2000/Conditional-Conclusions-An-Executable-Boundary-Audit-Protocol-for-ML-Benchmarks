#!/usr/bin/env python3
"""Evaluate a tiny WeatherBench 2 auxiliary metric-sensitivity check.

This script is intentionally lightweight. It operates on the HDF5 slice
produced by `scripts/convert_weatherbench2_aux_slice.py` and compares two
simple global baselines:

- persistence
- blurred persistence

The goal is not to recreate the OneForecast regional benchmark. The goal is to
test whether aggregate RMSE and a tail-focused RMSE can support different
interpretations even in a benchmark-complete public global setting.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np


DEFAULT_CHANNELS = [65, 68]
CHANNEL_LABELS = {
    65: "u10",
    68: "msl",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-h5", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--mean-npy", type=Path, default=None)
    parser.add_argument("--std-npy", type=Path, default=None)
    parser.add_argument("--channels", nargs="*", type=int, default=DEFAULT_CHANNELS)
    parser.add_argument("--horizon", type=int, default=1, help="Forecast step horizon in 6-hour increments.")
    parser.add_argument("--tail-quantile", type=float, default=0.9, help="Top quantile used for tail-focused RMSE.")
    parser.add_argument("--blur-kernel", type=int, default=3, help="Odd spatial kernel width for the blurred baseline.")
    parser.add_argument("--blur-passes", type=int, default=1, help="How many blur passes to apply.")
    return parser.parse_args()


def load_fields(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        if "fields" not in handle:
            raise KeyError(f"{path} does not contain a 'fields' dataset.")
        fields = handle["fields"][:]
    if fields.ndim != 4:
        raise ValueError(f"Expected [T, C, H, W] fields tensor, got shape {fields.shape}.")
    return fields.astype(np.float32)


def load_channel_stats(
    fields: np.ndarray,
    channels: list[int],
    mean_path: Path | None,
    std_path: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    if mean_path is not None and std_path is not None:
        means = np.load(mean_path).astype(np.float32).reshape(-1)
        stds = np.load(std_path).astype(np.float32).reshape(-1)
        channel_means = means[channels]
        channel_stds = stds[channels]
    else:
        subset = fields[:, channels, :, :]
        channel_means = subset.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
        channel_stds = subset.std(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    channel_stds = np.where(channel_stds < 1e-6, 1.0, channel_stds)
    return channel_means, channel_stds


def box_blur(frames: np.ndarray, kernel: int, passes: int) -> np.ndarray:
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError(f"blur-kernel must be a positive odd integer, got {kernel}.")
    if passes < 1:
        raise ValueError(f"blur-passes must be >= 1, got {passes}.")

    radius = kernel // 2
    result = frames.astype(np.float32, copy=True)

    for _ in range(passes):
        padded = np.pad(result, ((0, 0), (0, 0), (radius, radius), (radius, radius)), mode="edge")
        accum = np.zeros_like(result, dtype=np.float32)
        for dy in range(kernel):
            for dx in range(kernel):
                accum += padded[:, :, dy : dy + result.shape[2], dx : dx + result.shape[3]]
        result = accum / float(kernel * kernel)
    return result


def aggregate_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    diff = pred - target
    return float(np.sqrt(np.mean(np.square(diff, dtype=np.float64), dtype=np.float64)))


def channel_rmses(pred: np.ndarray, target: np.ndarray, labels: list[str]) -> dict[str, float]:
    diff = pred - target
    out: dict[str, float] = {}
    for idx in range(diff.shape[1]):
        out[labels[idx]] = float(np.sqrt(np.mean(np.square(diff[:, idx], dtype=np.float64), dtype=np.float64)))
    return out


def build_tail_mask(
    target: np.ndarray,
    channel_means: np.ndarray,
    channel_stds: np.ndarray,
    quantile: float,
) -> np.ndarray:
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"tail-quantile must be in (0, 1), got {quantile}.")

    normalized = (target - channel_means[None, :, None, None]) / channel_stds[None, :, None, None]
    severity = np.max(np.abs(normalized), axis=1)
    threshold = float(np.quantile(severity.reshape(-1), quantile))
    mask = severity >= threshold
    return mask


def masked_rmse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    diff = pred - target
    masked_values = diff.transpose(0, 2, 3, 1)[mask]
    return float(np.sqrt(np.mean(np.square(masked_values, dtype=np.float64), dtype=np.float64)))


def per_channel_masked_rmse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, labels: list[str]) -> dict[str, float]:
    diff = pred - target
    out: dict[str, float] = {}
    for idx, label in enumerate(labels):
        masked_values = diff[:, idx, :, :][mask]
        out[label] = float(np.sqrt(np.mean(np.square(masked_values, dtype=np.float64), dtype=np.float64)))
    return out


def summarize_model(
    name: str,
    pred: np.ndarray,
    target: np.ndarray,
    tail_mask: np.ndarray,
    labels: list[str],
) -> dict[str, object]:
    return {
        "name": name,
        "aggregate_rmse": aggregate_rmse(pred, target),
        "extreme_event_rmse": masked_rmse(pred, target, tail_mask),
        "per_channel_rmse": channel_rmses(pred, target, labels),
        "per_channel_extreme_event_rmse": per_channel_masked_rmse(pred, target, tail_mask, labels),
    }


def delta_summary(a: dict[str, object], b: dict[str, object]) -> dict[str, object]:
    delta_agg = float(a["aggregate_rmse"]) - float(b["aggregate_rmse"])
    delta_extreme = float(a["extreme_event_rmse"]) - float(b["extreme_event_rmse"])
    return {
        "aggregate_rmse_delta_persistence_minus_blurred": delta_agg,
        "extreme_event_rmse_delta_persistence_minus_blurred": delta_extreme,
        "aggregate_winner": "blurred_persistence" if delta_agg > 0 else "persistence",
        "extreme_event_winner": "blurred_persistence" if delta_extreme > 0 else "persistence",
        "metric_sensitive_divergence": (delta_agg > 0) != (delta_extreme > 0),
    }


def write_csv(path: Path, model_rows: list[dict[str, object]], labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "aggregate_rmse", "extreme_event_rmse"]
    fieldnames.extend(f"rmse_{label}" for label in labels)
    fieldnames.extend(f"extreme_rmse_{label}" for label in labels)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in model_rows:
            out = {
                "model": row["name"],
                "aggregate_rmse": row["aggregate_rmse"],
                "extreme_event_rmse": row["extreme_event_rmse"],
            }
            per_rmse = row["per_channel_rmse"]
            per_extreme = row["per_channel_extreme_event_rmse"]
            for label in labels:
                out[f"rmse_{label}"] = per_rmse[label]
                out[f"extreme_rmse_{label}"] = per_extreme[label]
            writer.writerow(out)


def main() -> None:
    args = parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    fields = load_fields(args.input_h5)
    channels = list(args.channels)
    labels = [CHANNEL_LABELS.get(channel, f"channel_{channel}") for channel in channels]

    if fields.shape[0] <= args.horizon:
        raise ValueError(f"Need more than {args.horizon} timesteps, got {fields.shape[0]}.")

    current = fields[:-args.horizon, channels, :, :]
    target = fields[args.horizon :, channels, :, :]

    persistence_pred = current.copy()
    blurred_pred = box_blur(current, kernel=args.blur_kernel, passes=args.blur_passes)

    channel_means, channel_stds = load_channel_stats(fields, channels, args.mean_npy, args.std_npy)
    tail_mask = build_tail_mask(target, channel_means, channel_stds, args.tail_quantile)

    persistence = summarize_model("persistence", persistence_pred, target, tail_mask, labels)
    blurred = summarize_model("blurred_persistence", blurred_pred, target, tail_mask, labels)
    comparison = delta_summary(persistence, blurred)

    summary = {
        "experiment": "weatherbench2_aux_metric_sensitivity",
        "input_h5": str(args.input_h5),
        "channels": {str(channel): label for channel, label in zip(channels, labels)},
        "horizon_steps": args.horizon,
        "tail_quantile": args.tail_quantile,
        "blur_kernel": args.blur_kernel,
        "blur_passes": args.blur_passes,
        "num_forecasts": int(target.shape[0]),
        "grid_shape": [int(target.shape[2]), int(target.shape[3])],
        "tail_fraction_observed": float(tail_mask.mean()),
        "models": [persistence, blurred],
        "comparison": comparison,
        "notes": (
            "Auxiliary WeatherBench 2 global-only check. This output is intended to test "
            "metric sensitivity in a benchmark-complete public setting, not to reproduce "
            "the OneForecast regional benchmark."
        ),
    }

    with args.output_json.open("w") as handle:
        json.dump(summary, handle, indent=2)

    if args.output_csv is not None:
        write_csv(args.output_csv, [persistence, blurred], labels)

    print(json.dumps(summary["comparison"], indent=2))
    print(f"Wrote JSON summary to: {args.output_json}")
    if args.output_csv is not None:
        print(f"Wrote CSV summary to: {args.output_csv}")


if __name__ == "__main__":
    main()
