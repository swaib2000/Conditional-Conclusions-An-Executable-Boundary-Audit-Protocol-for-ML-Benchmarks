"""Slice-stress audit.

A *slice* is a (data, time, location) selection used to test whether a benchmark
ranking is preserved or reverses across distribution shifts. Each slice carries
a ``provenance`` field that distinguishes ``official_split`` (released
benchmark split), ``constructed_proxy`` (synthetic proxy with documented
construction), and ``real_external`` (real data pulled from a public source
such as ERA5 ARCO, but not the benchmark's own split).

Slice records are intentionally compact so the audit JSON is reviewable in a
single page.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Slice:
    slice_id: str
    location: str
    provenance: str
    season: str | None = None
    date: str | None = None
    notes: str = ""
    extras: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def stability_summary(slice_records: list[dict]) -> dict:
    """Aggregate ``full vs coarse`` stability across slices.

    Each record must include ``delta_rmse_full_minus_coarse`` and
    ``delta_extreme_rmse_full_minus_coarse`` (sign convention: negative ⇒ full
    wins). Returns counts and the proportion of slices on which the full path
    wins each metric.
    """
    rmse_better = sum(1 for r in slice_records if r.get("delta_rmse_full_minus_coarse", 0) < 0)
    tail_better = sum(
        1 for r in slice_records if r.get("delta_extreme_rmse_full_minus_coarse", 0) < 0
    )
    flips = sum(
        1
        for r in slice_records
        if (r.get("delta_rmse_full_minus_coarse", 0) > 0)
        != (r.get("delta_extreme_rmse_full_minus_coarse", 0) > 0)
    )
    n = len(slice_records)
    return {
        "n_slices": n,
        "full_wins_rmse": rmse_better,
        "full_wins_extreme": tail_better,
        "metric_flips": flips,
        "rmse_full_win_rate": rmse_better / n if n else float("nan"),
        "extreme_full_win_rate": tail_better / n if n else float("nan"),
    }


def split_by_provenance(slice_records: list[dict]) -> dict[str, list[dict]]:
    """Group slice deltas by their declared provenance for the audit table."""
    out: dict[str, list[dict]] = {}
    for r in slice_records:
        prov = r.get("provenance", "unknown")
        out.setdefault(prov, []).append(r)
    return out
