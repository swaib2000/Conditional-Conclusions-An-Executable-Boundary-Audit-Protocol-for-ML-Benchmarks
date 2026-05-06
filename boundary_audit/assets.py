"""Asset-boundary audit: classify benchmark resources by their public availability.

A benchmark "asset" is any file, archive, or remote resource that an evaluator
must consult to reproduce a claimed result. Each asset is classified along two
axes:

- availability: ``public`` (downloadable from a stable URL with an open license),
  ``derived`` (produced locally by a deterministic script from public inputs),
  ``private`` (owned by the original authors and not released).
- role: ``test_data``, ``train_data``, ``checkpoint``, ``normalization``,
  ``evaluation_log``, ``code``, ``other``.

The audit emits a per-asset row plus a summary that distinguishes "official
public path" from "officially-claimed but not asset-complete path."
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Asset:
    name: str
    role: str
    availability: str
    location: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def hash_file(path: Path, chunk: int = 1 << 20) -> tuple[str, int]:
    """Return ``(sha256, size_bytes)`` for a local file. Read in chunks."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            buf = handle.read(chunk)
            if not buf:
                break
            h.update(buf)
            size += len(buf)
    return h.hexdigest(), size


def resolve(asset_dict: dict, repo_root: Path) -> Asset:
    """Convert a spec asset dict into a hydrated :class:`Asset`.

    ``location`` may be a relative repo path or a URL. Local files are hashed
    when present, but missing files do not raise — that is itself audit signal.
    """
    name = asset_dict["name"]
    role = asset_dict.get("role", "other")
    availability = asset_dict.get("availability", "private")
    location = asset_dict.get("location")
    notes = asset_dict.get("notes", "")
    declared_sha256 = asset_dict.get("sha256")
    sha256 = None
    size = None
    if location and not str(location).startswith(("http://", "https://", "gs://", "s3://")):
        local = (repo_root / location).resolve()
        if local.is_file():
            sha256, size = hash_file(local)
            if declared_sha256 and declared_sha256.lower() != sha256.lower():
                notes = (notes + " | INTEGRITY MISMATCH").strip(" |")
        else:
            notes = (notes + " | NOT FOUND ON DISK").strip(" |")
    elif declared_sha256:
        # Remote asset: keep the declared hash for the audit row but skip the
        # check (no offline verification possible).
        sha256 = declared_sha256
    return Asset(
        name=name,
        role=role,
        availability=availability,
        location=location,
        sha256=sha256,
        size_bytes=size,
        notes=notes,
    )


@dataclass
class AssetReport:
    rows: list[Asset] = field(default_factory=list)

    def to_dict(self) -> dict:
        by_avail: dict[str, int] = {}
        by_role: dict[str, int] = {}
        for a in self.rows:
            by_avail[a.availability] = by_avail.get(a.availability, 0) + 1
            by_role[a.role] = by_role.get(a.role, 0) + 1
        return {
            "rows": [a.to_dict() for a in self.rows],
            "summary": {
                "n_assets": len(self.rows),
                "by_availability": by_avail,
                "by_role": by_role,
                "is_asset_complete_for_official_path": all(
                    a.availability in ("public", "derived")
                    for a in self.rows
                    if a.role in ("test_data", "checkpoint", "normalization")
                ),
                "missing_official_assets": [
                    a.name
                    for a in self.rows
                    if a.availability == "private"
                    and a.role in ("test_data", "checkpoint", "normalization")
                ],
            },
        }


def audit_assets(spec_assets: list[dict], repo_root: Path) -> AssetReport:
    return AssetReport(rows=[resolve(a, repo_root) for a in spec_assets])
