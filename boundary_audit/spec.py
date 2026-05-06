"""Pydantic v2 schema for boundary-audit specs.

This module defines a typed schema for the YAML specs consumed by
``boundary_audit.audit.run``. It is intentionally permissive about extra
fields (``extra='allow'`` on most models) so that domain-specific spec
authors can attach extra metadata without breaking validation; required
fields and value enums are enforced strictly.

Two entry points:
- :func:`validate_file` parses a YAML/JSON spec file and returns a
  :class:`BenchmarkSpec` instance, raising ``pydantic.ValidationError`` on
  failure.
- :func:`json_schema` returns the JSON Schema (Draft 2020-12) for the
  full spec, suitable for writing to ``boundary_audit/spec.schema.json``.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Availability(str, Enum):
    """Closed enum for an asset's public-availability class.

    The audit driver downgrades a claim to ``unsupported (asset_integrity)``
    when an asset declared ``public`` is not present on disk; ``private`` and
    ``missing`` are surfaced as the headline asset-boundary callout; and
    ``derived`` is allowed but is excluded from the asset-complete check
    because the artifact was constructed locally.
    """

    public = "public"
    private = "private"
    derived = "derived"
    missing = "missing"


class MetricFamily(str, Enum):
    """Closed enum for the metric family a claim is evaluated under.

    Adding a new family here is a breaking schema change and requires bumping
    ``schema_version`` in the audit driver.
    """

    deterministic = "deterministic"
    tail = "tail"
    spectral = "spectral"
    calibration = "calibration"
    robustness = "robustness"


class SliceProvenance(str, Enum):
    """Closed enum for where a slice came from.

    ``official_split`` rows count toward the official-path asset-complete
    headline; ``constructed_proxy`` and ``real_external`` are evidence-only
    and never count toward asset-completeness.
    """

    official_split = "official_split"
    constructed_proxy = "constructed_proxy"
    real_external = "real_external"


class Benchmark(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    version: Optional[str] = None
    homepage: Optional[str] = None
    license: Optional[str] = None


class Asset(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    role: str
    availability: Availability
    location: Optional[str] = None
    notes: Optional[str] = None
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    upstream_url: Optional[str] = None

    @field_validator("name")
    @classmethod
    def _name_nonempty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Asset.name must be non-empty")
        return v


class SliceEvidenceRow(BaseModel):
    """A row of slice evidence; extra fields (e.g. metric deltas) are allowed."""

    model_config = ConfigDict(extra="allow")

    slice_id: str
    provenance: SliceProvenance


class Claim(BaseModel):
    model_config = ConfigDict(extra="allow")

    claim_id: str
    level: int = Field(ge=0, le=4)
    statement: str
    required_evidence: list[str] = Field(default_factory=list)
    metric_family: Optional[MetricFamily] = None
    slice_provenance: list[SliceProvenance] = Field(default_factory=list)

    @field_validator("claim_id")
    @classmethod
    def _claim_id_shape(cls, v: str) -> str:
        # Conventional prefix is "L<level>-..." but only the non-empty rule
        # is enforced here so old specs continue to validate.
        if not v or not v.strip():
            raise ValueError("Claim.claim_id must be non-empty")
        return v


class MetricRankEvidence(BaseModel):
    model_config = ConfigDict(extra="allow")

    source: Optional[str] = None
    note: Optional[str] = None


class BenchmarkSpec(BaseModel):
    """The top-level boundary-audit spec.

    The ``schema_version`` field defaults to ``boundary_audit/v1`` and is
    only checked for forward-compatibility; older specs without it remain
    valid.
    """

    model_config = ConfigDict(extra="allow")

    schema_version: str = "boundary_audit/v1"
    benchmark: Benchmark
    repo_root: str = "."
    assets: list[Asset] = Field(default_factory=list)
    slice_evidence: list[SliceEvidenceRow] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    metric_rank_evidence: Optional[MetricRankEvidence] = None

    @field_validator("assets")
    @classmethod
    def _assets_unique(cls, v: list[Asset]) -> list[Asset]:
        seen: set[str] = set()
        for a in v:
            if a.name in seen:
                raise ValueError(f"Duplicate asset name: {a.name!r}")
            seen.add(a.name)
        return v

    @field_validator("claims")
    @classmethod
    def _claim_ids_unique(cls, v: list[Claim]) -> list[Claim]:
        seen: set[str] = set()
        for c in v:
            if c.claim_id in seen:
                raise ValueError(f"Duplicate claim_id: {c.claim_id!r}")
            seen.add(c.claim_id)
        return v


# --------------------------------------------------------------------------- #
# Loaders                                                                     #
# --------------------------------------------------------------------------- #


def _load_text(path: Path) -> dict[str, Any]:
    text = path.read_text()
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to read .yaml specs") from exc
        return yaml.safe_load(text)
    return json.loads(text)


def validate_file(path: str | Path) -> BenchmarkSpec:
    """Validate a spec file on disk; raises ``pydantic.ValidationError``."""

    return BenchmarkSpec.model_validate(_load_text(Path(path)))


def json_schema() -> dict[str, Any]:
    """Return the JSON Schema (Draft 2020-12) for :class:`BenchmarkSpec`."""

    return BenchmarkSpec.model_json_schema()
