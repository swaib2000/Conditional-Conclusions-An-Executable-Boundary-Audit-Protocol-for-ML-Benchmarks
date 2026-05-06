#!/usr/bin/env python3
"""Pull the public HELM-Lite v1.0.0 release tables and build a metric-sensitivity
audit-evidence JSON.

HELM-Lite publishes its release-level scenario summary tables at:
    https://storage.googleapis.com/crfm-helm-public/gzip/lite/benchmark_output/releases/<RELEASE>/...

This script fetches:
    groups.json                         -- list of scenario groups
    groups/json/core_scenarios_accuracy.json      -- 30 models x 10 scenarios accuracy table
    groups/json/core_scenarios_efficiency.json    -- same shape, observed inference time

and writes:
    runs/helm_lite/helm_lite_release.json         -- raw payloads (release pin + URLs)
    runs/helm_lite/helm_lite_metric_sensitivity.json -- per-scenario rank correlation,
        per-scenario top-1 winner under accuracy vs efficiency, top-1 flip count.

The audit-spec L0 + L3 claims point at these two output JSONs as required
evidence. Asset-boundary callout: per-instance raw model outputs (under the
HELM ``runs/`` prefix) are NOT in the release-level tables, mirroring the
OneForecast asset-incomplete pattern.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "helm_lite"

# HELM-Lite v1.0.0 has the canonical "30-model" public release table.
DEFAULT_RELEASE = "v1.0.0"
BASE_FMT = "https://storage.googleapis.com/crfm-helm-public/gzip/lite/benchmark_output/releases/{release}"

GROUP_TABLES = {
    "core_scenarios_accuracy": "groups/json/core_scenarios_accuracy.json",
    "core_scenarios_efficiency": "groups/json/core_scenarios_efficiency.json",
    "core_scenarios_general_information": "groups/json/core_scenarios_general_information.json",
}


def _http_get(url: str, timeout: int = 30) -> bytes:
    return urllib.request.urlopen(url, timeout=timeout).read()


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def fetch_release(release: str, out_dir: Path) -> dict:
    base = BASE_FMT.format(release=release)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = {}
    sources = []
    for name, path in GROUP_TABLES.items():
        url = f"{base}/{path}"
        print(f"  GET {url}", flush=True)
        payload = _http_get(url)
        # Re-write to local cache so the audit driver can verify required_evidence on disk.
        local_path = out_dir / f"{name}.json"
        local_path.write_bytes(payload)
        raw[name] = json.loads(payload)
        sources.append({
            "name": name,
            "url": url,
            "local_path": str(local_path.relative_to(ROOT)),
            "sha256": _sha256(payload),
            "size_bytes": len(payload),
        })
    release_meta = {
        "schema": "helm_lite_release/v1",
        "release": release,
        "release_url": base,
        "n_tables": len(raw),
        "sources": sources,
    }
    (out_dir / "helm_lite_release.json").write_text(json.dumps(release_meta, indent=2))
    return raw


# --------------------------------------------------------------------------- #
# Metric-sensitivity analysis                                                 #
# --------------------------------------------------------------------------- #


def _spearman(a: list[float], b: list[float]) -> float:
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


def _table_to_per_scenario(payload: dict, lower_is_better: bool) -> dict[str, dict[str, float]]:
    """Return {scenario_label: {model_label: score}}.

    HELM tables are formatted as a header (list of column descriptors) and
    rows (each a list of cells). The first column is the model name; cell.value
    is None for "no run" entries; we drop those models from a scenario when
    they have no score.
    """
    headers = payload["header"]
    # Skip first ("Model/adapter") and second ("Mean win rate") columns.
    scenarios = [h["value"] for h in headers[2:]]
    out: dict[str, dict[str, float]] = {s: {} for s in scenarios}
    for row in payload["rows"]:
        model = row[0]["value"]
        for j, cell in enumerate(row[2:]):
            v = cell.get("value") if isinstance(cell, dict) else cell
            if v is None:
                continue
            try:
                fv = float(v)
            except Exception:
                continue
            out[scenarios[j]][model] = fv
    return out


def metric_sensitivity(raw: dict, lower_is_better_metric: str = "core_scenarios_efficiency") -> dict:
    acc = _table_to_per_scenario(raw["core_scenarios_accuracy"], lower_is_better=False)
    eff = _table_to_per_scenario(raw["core_scenarios_efficiency"], lower_is_better=True)

    rows = []
    n_flips = 0
    for scenario in acc:
        # The two tables share scenario labels but the column-name suffix differs:
        # the efficiency table uses the suffix " - Observed inference time (s)" while
        # accuracy uses metric-specific suffixes like "NarrativeQA - F1". So we match
        # by scenario *prefix* (everything before the first " - ").
        acc_models = acc[scenario]
        eff_match = None
        for eff_label, eff_models in eff.items():
            if eff_label.split(" - ")[0] == scenario.split(" - ")[0]:
                eff_match = (eff_label, eff_models)
                break
        if eff_match is None:
            continue
        eff_label, eff_models = eff_match
        common = sorted(set(acc_models) & set(eff_models))
        if len(common) < 2:
            continue

        a = [acc_models[m] for m in common]   # accuracy: higher is better
        e = [eff_models[m] for m in common]   # efficiency: lower is better
        # Convert to a common "lower-is-better" ranking by negating accuracy.
        rho = _spearman([-x for x in a], e)

        winner_acc = max(common, key=lambda m: acc_models[m])
        winner_eff = min(common, key=lambda m: eff_models[m])
        flip = winner_acc != winner_eff
        n_flips += int(flip)
        rows.append({
            "scenario_accuracy_label": scenario,
            "scenario_efficiency_label": eff_label,
            "n_models_common": len(common),
            "spearman_acc_vs_efficiency_lower_is_better": rho,
            "winner_accuracy": winner_acc,
            "winner_efficiency": winner_eff,
            "top1_flip": flip,
        })

    summary = {
        "schema": "helm_lite_metric_sensitivity/v1",
        "n_scenarios_compared": len(rows),
        "n_top1_flips": n_flips,
        "flip_rate": n_flips / len(rows) if rows else float("nan"),
        "rows": rows,
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--release", default=DEFAULT_RELEASE)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    print(f"[helm-lite] release={args.release}", flush=True)
    raw = fetch_release(args.release, args.out_dir)
    summary = metric_sensitivity(raw)
    out_path = args.out_dir / "helm_lite_metric_sensitivity.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[helm-lite] wrote {out_path}", flush=True)
    print(f"  n_scenarios={summary['n_scenarios_compared']}  "
          f"n_top1_flips={summary['n_top1_flips']}  "
          f"flip_rate={summary['flip_rate']:.3f}")
    for r in summary["rows"][:8]:
        print(f"    {r['scenario_accuracy_label'][:35]:35s}  "
              f"acc_winner={r['winner_accuracy'][:25]:25s}  "
              f"eff_winner={r['winner_efficiency'][:25]:25s}  "
              f"flip={r['top1_flip']}  rho={r['spearman_acc_vs_efficiency_lower_is_better']:+.3f}")


if __name__ == "__main__":
    main()
