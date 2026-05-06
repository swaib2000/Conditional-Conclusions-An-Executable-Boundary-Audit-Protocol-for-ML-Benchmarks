"""Claim-ladder audit.

The claim ladder distinguishes claims by the asset boundary they require:

- L0  Infrastructure: "the official path is executable in this environment."
- L1  Local controlled: "on a controlled subset, modeling choice X is preferred
       under metric M."
- L2  Within-benchmark portability: "the controlled finding generalizes to
       additional slices of the same benchmark."
- L3  Cross-benchmark portability: "the metric- or slice-sensitivity finding is
       reproduced on at least one other public benchmark."

Each claim carries an ``evidence`` list of run IDs and a ``status`` field which
is recomputed by :func:`evaluate` from the available evidence rather than being
hard-coded in the spec. This is what makes the ladder *auditable*: a missing
artifact downgrades a claim automatically.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Claim:
    claim_id: str
    level: int
    statement: str
    required_evidence: list[str] = field(default_factory=list)
    metric_family: str = "deterministic"
    slice_provenance: list[str] = field(default_factory=list)
    status: str = "unknown"
    found_evidence: list[str] = field(default_factory=list)
    missing_evidence: list[str] = field(default_factory=list)
    invalid_evidence: list[str] = field(default_factory=list)
    failure_reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _is_evidence_invalid(path: Path) -> tuple[bool, str | None]:
    """Decide whether a file present on disk is a usable piece of evidence.

    Returns ``(is_invalid, reason)``. An empty file, a .json file that fails to
    parse, or a .csv file with no rows is treated as invalid; everything else
    is treated as valid (we deliberately do not type-check HDF5 internals --
    that is the consumer script's responsibility).
    """
    import json

    try:
        size = path.stat().st_size
    except OSError as exc:
        return True, f"stat_failed: {exc}"
    if size == 0:
        return True, "empty_file"
    suf = path.suffix.lower()
    if suf == ".json":
        try:
            json.loads(path.read_text())
        except Exception as exc:  # noqa: BLE001 -- any parse error is "invalid"
            return True, f"json_parse_error: {type(exc).__name__}"
    elif suf == ".csv":
        try:
            text = path.read_text()
        except Exception as exc:  # noqa: BLE001
            return True, f"csv_read_error: {type(exc).__name__}"
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) <= 1:
            return True, "csv_no_data_rows"
    return False, None


def evaluate(claims: list[dict], repo_root: Path) -> list[Claim]:
    """Resolve each spec claim by checking that all required evidence files exist.

    Status values:
    - ``supported`` -- every required evidence file exists locally and parses
    - ``partial``   -- some evidence missing
    - ``unsupported`` -- no required evidence found, or all found files invalid

    ``failure_reason`` carries a short machine-readable code:
    ``missing_evidence`` (file not on disk), ``evidence_invalid``
    (file present but empty / unparseable), or ``None`` for supported claims.
    A claim with both missing and invalid files is marked ``unsupported`` with
    reason ``missing_evidence`` (the more upstream failure is surfaced first).
    """
    resolved: list[Claim] = []
    for spec in claims:
        c = Claim(
            claim_id=spec["claim_id"],
            level=int(spec.get("level", 1)),
            statement=spec.get("statement", ""),
            required_evidence=list(spec.get("required_evidence", [])),
            metric_family=spec.get("metric_family", "deterministic"),
            slice_provenance=list(spec.get("slice_provenance", [])),
        )
        if not c.required_evidence:
            c.status = "unknown"
            resolved.append(c)
            continue

        found, missing, invalid = [], [], []
        for rel in c.required_evidence:
            full = repo_root / rel
            if not full.exists():
                missing.append(rel)
                continue
            is_invalid, _reason = _is_evidence_invalid(full)
            if is_invalid:
                invalid.append(rel)
            else:
                found.append(rel)
        c.found_evidence = found
        c.missing_evidence = missing
        c.invalid_evidence = invalid

        if missing and not found and not invalid:
            c.status = "unsupported"
            c.failure_reason = "missing_evidence"
        elif missing:
            c.status = "partial"
            c.failure_reason = "missing_evidence"
        elif invalid and not found:
            c.status = "unsupported"
            c.failure_reason = "evidence_invalid"
        elif invalid:
            c.status = "partial"
            c.failure_reason = "evidence_invalid"
        else:
            c.status = "supported"
            c.failure_reason = None
        resolved.append(c)
    return resolved


def summary(claims: list[Claim]) -> dict:
    by_level = {0: {"supported": 0, "partial": 0, "unsupported": 0, "unknown": 0}}
    for c in claims:
        by_level.setdefault(
            c.level, {"supported": 0, "partial": 0, "unsupported": 0, "unknown": 0}
        )
        by_level[c.level][c.status] += 1
    return {
        "n_claims": len(claims),
        "by_level": by_level,
        "supported_claim_ids": [c.claim_id for c in claims if c.status == "supported"],
        "partial_claim_ids": [c.claim_id for c in claims if c.status == "partial"],
        "unsupported_claim_ids": [c.claim_id for c in claims if c.status == "unsupported"],
    }
