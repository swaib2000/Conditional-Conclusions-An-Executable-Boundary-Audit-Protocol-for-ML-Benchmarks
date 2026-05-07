"""Metric-rank-correlation analysis.

Given a (model x metric) score matrix, produce:

- a Spearman rank-correlation matrix between metrics (lower-is-better, so each
  metric is converted to a rank where 1 = best);
- a per-metric winner table;
- ranking-divergence flags for every pair of metrics that disagree on their
  top model.

Inputs are deliberately simple: a list of dicts ``[{"model": ..., "metric_x":
v, ...}]`` plus an optional ``higher_is_better`` set so skill scores are
inverted automatically.

This is what produces the headline "metric-rank-correlation matrix" referenced
in the paper's Discussion / Appendix.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


HIGHER_IS_BETTER_DEFAULT = {"acc", "sedi"}


def _as_array(rows: list[dict], metric: str) -> np.ndarray:
    return np.array([float(r[metric]) for r in rows], dtype=np.float64)


def rankings(
    rows: list[dict],
    metrics: Iterable[str],
    higher_is_better: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Return per-metric ranks where 1 = best."""
    higher_is_better = set(higher_is_better or HIGHER_IS_BETTER_DEFAULT)
    out: dict[str, np.ndarray] = {}
    for m in metrics:
        scores = _as_array(rows, m)
        if m in higher_is_better:
            scores = -scores
        order = scores.argsort(kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
        # average tied ranks
        unique_vals, inverse = np.unique(scores, return_inverse=True)
        for ui in range(len(unique_vals)):
            mask = inverse == ui
            if mask.sum() > 1:
                ranks[mask] = ranks[mask].mean()
        out[m] = ranks
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != len(b) or len(a) < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


def correlation_matrix(
    rows: list[dict],
    metrics: list[str],
    higher_is_better: set[str] | None = None,
) -> dict:
    ranks = rankings(rows, metrics, higher_is_better)
    n = len(metrics)
    mat = np.full((n, n), np.nan)
    for i, mi in enumerate(metrics):
        for j, mj in enumerate(metrics):
            mat[i, j] = spearman(ranks[mi], ranks[mj])
    winners = {m: rows[int(ranks[m].argmin())].get("model", "?") for m in metrics}
    divergences = []
    for i, mi in enumerate(metrics):
        for j in range(i + 1, n):
            mj = metrics[j]
            if winners[mi] != winners[mj]:
                divergences.append(
                    {
                        "metric_a": mi,
                        "winner_a": winners[mi],
                        "metric_b": mj,
                        "winner_b": winners[mj],
                        "spearman": float(mat[i, j]),
                    }
                )
    return {
        "metrics": metrics,
        "matrix": mat.tolist(),
        "winners": winners,
        "ranking_divergences": divergences,
        "n_models": len(rows),
    }
