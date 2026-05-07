#!/usr/bin/env python3
"""Pull the public Robustbench ImageNet-C leaderboard data and build a
metric-sensitivity audit-evidence JSON.

For ImageNet-C Robustbench publishes:
  model_info/imagenet/corruptions/<model>.json    -- per-model clean_acc,
      mean corruption accuracy, and mean Corruption Error (mCE).
  model_info/imagenet/corruptions/unaggregated_results.csv -- per-model
      accuracies on each (corruption_type, severity) cell of ImageNet-C.

This script downloads both, groups the 15 corruption types into the four
canonical Hendrycks 2019 categories (noise, blur, weather, digital),
and computes:

  - Per-model mean accuracy under each metric family (clean, all-corruption
    mean, noise, blur, weather, digital).
  - Top-1 winner under each family.
  - Spearman rank correlation across metric families.
  - Top-1 disagreement count across the (5 choose 2) family pairs.

Output:
  runs/robustbench_imagenetc/robustbench_imagenetc_release.json   -- pin + SHAs
  runs/robustbench_imagenetc/per_model_summary.json                -- per-model
                                                                       per-family
                                                                       accuracies
  runs/robustbench_imagenetc/metric_family_disagreement.json       -- the
                                                                       headline
                                                                       audit
                                                                       evidence
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "robustbench_imagenetc"

GITHUB_API = "https://api.github.com/repos/RobustBench/robustbench/git/trees/master?recursive=1"
RAW_BASE = "https://raw.githubusercontent.com/RobustBench/robustbench/master"

# Canonical Hendrycks 2019 grouping of the 15 ImageNet-C corruption types.
CORRUPTION_FAMILIES = {
    "noise":   ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur":    ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog", "brightness"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}


def _http_get(url: str, timeout: int = 30) -> bytes:
    return urllib.request.urlopen(url, timeout=timeout).read()


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def list_imagenet_corruption_models() -> list[str]:
    tree = json.loads(_http_get(GITHUB_API))["tree"]
    out = []
    for it in tree:
        p = it["path"]
        if (
            it["type"] == "blob"
            and p.startswith("model_info/imagenet/corruptions/")
            and p.endswith(".json")
        ):
            out.append(Path(p).stem)
    return sorted(out)


def fetch_release(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = []

    # Per-model JSONs
    models_dir = out_dir / "model_info"
    models_dir.mkdir(exist_ok=True)
    model_names = list_imagenet_corruption_models()
    print(f"  found {len(model_names)} ImageNet-C model files", flush=True)
    for name in model_names:
        url = f"{RAW_BASE}/model_info/imagenet/corruptions/{name}.json"
        payload = _http_get(url)
        local = models_dir / f"{name}.json"
        local.write_bytes(payload)
        sources.append({
            "name": f"model_info/{name}",
            "url": url,
            "local_path": str(local.relative_to(ROOT)),
            "sha256": _sha256(payload),
            "size_bytes": len(payload),
        })

    # Unaggregated per-(model, corruption, severity) CSV
    url_csv = f"{RAW_BASE}/model_info/imagenet/corruptions/unaggregated_results.csv"
    payload = _http_get(url_csv)
    csv_local = out_dir / "unaggregated_results.csv"
    csv_local.write_bytes(payload)
    sources.append({
        "name": "unaggregated_results",
        "url": url_csv,
        "local_path": str(csv_local.relative_to(ROOT)),
        "sha256": _sha256(payload),
        "size_bytes": len(payload),
    })

    release_meta = {
        "schema": "robustbench_imagenetc_release/v1",
        "source": "Robustbench (https://robustbench.github.io/) ImageNet-C track",
        "n_model_info_files": len(model_names),
        "model_names": model_names,
        "sources": sources,
    }
    (out_dir / "robustbench_imagenetc_release.json").write_text(
        json.dumps(release_meta, indent=2)
    )
    return release_meta


# --------------------------------------------------------------------------- #
# Per-model summary                                                           #
# --------------------------------------------------------------------------- #


def _safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def parse_unaggregated(csv_path: Path) -> tuple[list[str], list[str], list[int], list[list[float | None]]]:
    """Return (models, corruption_types, severities, matrix[model][col]).

    Robustbench's CSV has a two-row header: the *first* row repeats each
    corruption-type 5 times (once per severity 1..5); the *second* row has
    severity index. We reconstruct (corruption_type[i], severity[i]) per
    column, with the very first column being the model identifier.
    """
    text = csv_path.read_text()
    rows = list(csv.reader(io.StringIO(text)))
    header = rows[0]
    severities_row = rows[1]
    # header[0] is empty; header[1:] are corruption-type repeats x5
    corruption_types = header[1:]
    severities = [int(s) for s in severities_row[1:]]
    models = []
    matrix = []
    for r in rows[2:]:
        if not r or not r[0]:
            continue
        models.append(r[0])
        matrix.append([_safe_float(c) for c in r[1:]])
    return models, corruption_types, severities, matrix


def per_model_summary(model_info_dir: Path, models: list[str], corruption_types: list[str],
                      severities: list[int], matrix: list[list[float | None]]) -> dict:
    """Return a per-model dict with clean_acc, all-corruption mean, and per-family means."""
    rows = []
    for i, model in enumerate(models):
        # Per-family mean accuracy
        per_family: dict[str, float] = {}
        for family, types in CORRUPTION_FAMILIES.items():
            cells = [
                matrix[i][j] for j, ct in enumerate(corruption_types)
                if ct in types and matrix[i][j] is not None
            ]
            per_family[family] = float(sum(cells) / len(cells)) if cells else float("nan")
        all_cells = [v for v in matrix[i] if v is not None]
        all_corruption_mean = float(sum(all_cells) / len(all_cells)) if all_cells else float("nan")

        # Pull clean_acc from the per-model JSON
        info_path = model_info_dir / f"{model}.json"
        clean_acc = float("nan")
        mce = float("nan")
        if info_path.exists():
            d = json.loads(info_path.read_text())
            clean_acc = _safe_float(d.get("clean_acc")) or float("nan")
            mce = _safe_float(d.get("corruptions_mce")) or float("nan")

        rows.append({
            "model": model,
            "clean_acc": clean_acc,
            "all_corruption_mean_acc": all_corruption_mean,
            "per_family_mean_acc": per_family,
            "corruptions_mce": mce,
        })
    return {"schema": "robustbench_imagenetc_per_model/v1", "rows": rows}


# --------------------------------------------------------------------------- #
# Metric-family disagreement                                                  #
# --------------------------------------------------------------------------- #


def _spearman(a: list[float], b: list[float]) -> float:
    if any(v != v for v in a + b):  # any NaN
        return float("nan")
    n = len(a)
    if n < 2:
        return float("nan")

    def ranks(xs):
        order = sorted(range(n), key=lambda i: xs[i])
        rk = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk

    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    da = sum((ra[i] - ma) ** 2 for i in range(n)) ** 0.5
    db = sum((rb[i] - mb) ** 2 for i in range(n)) ** 0.5
    return float("nan") if da == 0 or db == 0 else num / (da * db)


def _fisher_z_ci(rho: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Approximate two-sided CI for a Spearman/Pearson rho via Fisher's z.

    The Fisher z-transform z = atanh(rho) is approximately normal with
    variance 1/(n-3); the inverse-tanh of the z-CI gives a CI on rho. Returns
    NaN bounds when n <= 3 or when rho is +-1 (z saturates).
    """
    import math
    if n <= 3 or rho >= 1.0 or rho <= -1.0 or rho != rho:
        return (float("nan"), float("nan"))
    z = 0.5 * math.log((1 + rho) / (1 - rho))
    se = 1.0 / math.sqrt(n - 3)
    # Two-sided 1-alpha CI: z +/- z_{1-alpha/2} * se. For alpha=0.05, z_{0.975}=1.96.
    z_half = 1.959963984540054
    z_lo = z - z_half * se
    z_hi = z + z_half * se
    rho_lo = math.tanh(z_lo)
    rho_hi = math.tanh(z_hi)
    return (rho_lo, rho_hi)


def metric_family_disagreement(per_model: dict) -> dict:
    """Compute pairwise Spearman + top-1 winner per metric family."""
    rows = per_model["rows"]
    models = [r["model"] for r in rows]
    families: dict[str, list[float]] = {}
    families["clean_acc"] = [r["clean_acc"] for r in rows]
    families["all_corruption_mean_acc"] = [r["all_corruption_mean_acc"] for r in rows]
    for fam in CORRUPTION_FAMILIES:
        families[f"{fam}_mean_acc"] = [r["per_family_mean_acc"][fam] for r in rows]

    # Top-1 winner per family (highest accuracy is best)
    winners = {}
    for fam, vals in families.items():
        if any(v != v for v in vals):
            winners[fam] = None
        else:
            winners[fam] = models[max(range(len(vals)), key=lambda k: vals[k])]

    # Pairwise Spearman across families
    fam_names = list(families.keys())
    pairwise: list[dict] = []
    n_disagreements = 0
    n_pairs = 0
    for i in range(len(fam_names)):
        for j in range(i + 1, len(fam_names)):
            f1, f2 = fam_names[i], fam_names[j]
            rho = _spearman(families[f1], families[f2])
            disagree = winners[f1] != winners[f2] if winners[f1] and winners[f2] else None
            n_pairs += 1
            if disagree:
                n_disagreements += 1
            rho_lo, rho_hi = _fisher_z_ci(rho, n=len(models))
            pairwise.append({
                "metric_a": f1,
                "metric_b": f2,
                "spearman": rho,
                "spearman_fisher_lo": rho_lo,
                "spearman_fisher_hi": rho_hi,
                "winner_a": winners[f1],
                "winner_b": winners[f2],
                "top1_disagreement": disagree,
            })

    return {
        "schema": "robustbench_imagenetc_metric_family_disagreement/v1",
        "n_models": len(models),
        "n_families": len(fam_names),
        "families": fam_names,
        "winners_per_family": winners,
        "n_pairs_compared": n_pairs,
        "n_top1_disagreements": n_disagreements,
        "disagreement_rate": n_disagreements / n_pairs if n_pairs else float("nan"),
        "pairwise": pairwise,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    print("[robustbench-imagenetc] fetching release", flush=True)
    fetch_release(args.out_dir)

    print("[robustbench-imagenetc] parsing unaggregated CSV", flush=True)
    models, corruption_types, severities, matrix = parse_unaggregated(
        args.out_dir / "unaggregated_results.csv"
    )
    print(f"  models={len(models)}  corruption-type x severity columns={len(corruption_types)}")

    summary = per_model_summary(
        args.out_dir / "model_info", models, corruption_types, severities, matrix
    )
    (args.out_dir / "per_model_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[robustbench-imagenetc] wrote per_model_summary.json", flush=True)

    disagreement = metric_family_disagreement(summary)
    (args.out_dir / "metric_family_disagreement.json").write_text(
        json.dumps(disagreement, indent=2)
    )
    print(f"[robustbench-imagenetc] wrote metric_family_disagreement.json", flush=True)
    print(
        f"  n_models={disagreement['n_models']}  n_families={disagreement['n_families']}  "
        f"top-1 disagreements: {disagreement['n_top1_disagreements']}/{disagreement['n_pairs_compared']} "
        f"({disagreement['disagreement_rate']:.0%})"
    )
    print("  winners per family:")
    for f, w in disagreement["winners_per_family"].items():
        print(f"    {f:30s} -> {w}")


if __name__ == "__main__":
    main()
