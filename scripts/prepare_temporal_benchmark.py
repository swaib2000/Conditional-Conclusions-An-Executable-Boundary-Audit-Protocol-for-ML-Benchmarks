#!/usr/bin/env python3
"""Prepare deterministic temporal benchmark splits with data-scaling subsets.

This script creates symlink-based dataset folders so the existing training code
can be reused without modifying data loading.
"""

import argparse
import json
import math
import os
from pathlib import Path


DEFAULT_SCALES = [5, 10, 25, 50, 100]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--global-root", required=True, type=Path)
    parser.add_argument("--regional-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--train-years", nargs="+", type=int, required=True)
    parser.add_argument("--valid-years", nargs="+", type=int, required=True)
    parser.add_argument("--test-years", nargs="+", type=int, required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=DEFAULT_SCALES)
    parser.add_argument("--smoke_mode", action="store_true")
    return parser.parse_args()


def file_map(root: Path):
    mapping = {}
    for path in sorted(root.glob("*.h5")):
        try:
            year = int(path.stem)
        except ValueError:
            continue
        mapping[year] = path.resolve()
    return mapping


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def safe_symlink(src: Path, dst: Path):
    ensure_parent(dst)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def link_years(years, src_map, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    linked = []
    for year in years:
        if year not in src_map:
            raise FileNotFoundError(f"Missing file for year {year} under {dst_dir}")
        src = src_map[year]
        dst = dst_dir / src.name
        safe_symlink(src, dst)
        linked.append(year)
    return linked


def select_evenly_spaced(years, keep_count):
    if keep_count >= len(years):
        return list(years)
    if keep_count <= 1:
        return [years[0]]
    indices = []
    for idx in range(keep_count):
        raw = round(idx * (len(years) - 1) / (keep_count - 1))
        indices.append(raw)
    deduped = []
    seen = set()
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            deduped.append(years[idx])
    cursor = 0
    while len(deduped) < keep_count:
        year = years[cursor]
        if year not in deduped:
            deduped.append(year)
        cursor += 1
    return sorted(deduped)


def copy_norm_files(global_root: Path, target_root: Path):
    for filename in ["mean.npy", "std.npy"]:
        src = global_root / filename
        if src.exists():
            safe_symlink(src.resolve(), target_root / filename)


def main():
    args = parse_args()

    global_years = file_map(args.global_root)
    regional_years = file_map(args.regional_root)

    metadata = {
        "split_type": "temporal",
        "train_years_full": sorted(args.train_years),
        "valid_years": sorted(args.valid_years),
        "test_years": sorted(args.test_years),
        "scales": {},
    }

    scales = [min(sorted(args.scales))] if args.smoke_mode else sorted(args.scales)
    for scale in scales:
        keep_count = max(1, math.ceil(len(args.train_years) * scale / 100.0))
        scaled_train_years = select_evenly_spaced(sorted(args.train_years), keep_count)
        scale_root = args.output_root / f"temporal_scale_{scale}"

        global_out = scale_root / "global"
        regional_out = scale_root / "regional"

        copy_norm_files(args.global_root, global_out)

        linked = {
            "scale": scale,
            "train_years": scaled_train_years,
            "valid_years": sorted(args.valid_years),
            "test_years": sorted(args.test_years),
        }

        link_years(scaled_train_years, global_years, global_out / "train")
        link_years(args.valid_years, global_years, global_out / "valid")
        link_years(args.test_years, global_years, global_out / "test")

        link_years(scaled_train_years, regional_years, regional_out / "train")
        link_years(args.valid_years, regional_years, regional_out / "valid")
        link_years(args.test_years, regional_years, regional_out / "test")

        metadata["scales"][str(scale)] = linked

    args.output_root.mkdir(parents=True, exist_ok=True)
    with open(args.output_root / "benchmark_split_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)

    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
