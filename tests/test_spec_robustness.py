"""Failure-mode tests for the audit driver.

These tests exercise four adversarial / careless scenarios that a spec
author can hit. None of them should crash the driver; each must downgrade
the affected claim or asset row to a documented status with a clear
``failure_reason``. Run via:

    PYTHONPATH=. python -m pytest tests/test_spec_robustness.py -q

If pytest is unavailable, this file can be invoked directly:

    PYTHONPATH=. python tests/test_spec_robustness.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running without pytest (basic asserts).
try:
    import pytest  # noqa: F401
    HAVE_PYTEST = True
except ImportError:
    HAVE_PYTEST = False

from boundary_audit import assets as assets_mod
from boundary_audit import claim_ladder as cl_mod


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _setup_repo(tmp_path: Path) -> Path:
    (tmp_path / "runs").mkdir()
    return tmp_path


# --------------------------------------------------------------------------- #
# 1. Asset SHA-256 mismatch                                                   #
# --------------------------------------------------------------------------- #


def test_asset_sha256_mismatch_flags_integrity(tmp_path: Path) -> None:
    """A spec-declared sha256 that doesn't match the on-disk file must be
    flagged in the asset row's notes as INTEGRITY MISMATCH."""
    repo = _setup_repo(tmp_path)
    f = repo / "data" / "thing.bin"
    f.parent.mkdir()
    f.write_bytes(b"hello world")
    declared_wrong = "0" * 64

    row = assets_mod.resolve(
        {"name": "thing", "role": "test_data", "availability": "public",
         "location": "data/thing.bin", "sha256": declared_wrong},
        repo,
    )
    assert row.sha256 is not None
    assert row.sha256 != declared_wrong
    assert "INTEGRITY MISMATCH" in row.notes


def test_asset_sha256_match_does_not_flag(tmp_path: Path) -> None:
    """When declared and computed sha256 agree, no integrity flag is added."""
    repo = _setup_repo(tmp_path)
    f = repo / "data" / "thing.bin"
    f.parent.mkdir()
    f.write_bytes(b"abc")
    real_sha, _ = assets_mod.hash_file(f)

    row = assets_mod.resolve(
        {"name": "thing", "role": "test_data", "availability": "public",
         "location": "data/thing.bin", "sha256": real_sha},
        repo,
    )
    assert "INTEGRITY MISMATCH" not in row.notes


# --------------------------------------------------------------------------- #
# 2. required_evidence path missing on disk                                   #
# --------------------------------------------------------------------------- #


def test_claim_missing_evidence_downgrades_to_unsupported(tmp_path: Path) -> None:
    """A claim whose required_evidence file is absent gets status=unsupported
    with failure_reason='missing_evidence'."""
    repo = _setup_repo(tmp_path)
    claims = [
        {
            "claim_id": "L1-test",
            "level": 1,
            "statement": "demo claim",
            "required_evidence": ["runs/does_not_exist.json"],
        }
    ]
    [c] = cl_mod.evaluate(claims, repo)
    assert c.status == "unsupported"
    assert c.failure_reason == "missing_evidence"
    assert c.missing_evidence == ["runs/does_not_exist.json"]
    assert c.found_evidence == []


# --------------------------------------------------------------------------- #
# 3. required_evidence file present but empty / unparseable                   #
# --------------------------------------------------------------------------- #


def test_claim_empty_evidence_downgrades(tmp_path: Path) -> None:
    """An empty required_evidence file must be marked invalid, not silently
    accepted."""
    repo = _setup_repo(tmp_path)
    p = repo / "runs" / "empty.json"
    p.write_text("")

    claims = [{
        "claim_id": "L0-empty",
        "level": 0,
        "statement": "evidence file is empty",
        "required_evidence": ["runs/empty.json"],
    }]
    [c] = cl_mod.evaluate(claims, repo)
    assert c.status == "unsupported"
    assert c.failure_reason == "evidence_invalid"
    assert "runs/empty.json" in c.invalid_evidence


def test_claim_unparseable_json_downgrades(tmp_path: Path) -> None:
    """A required_evidence .json that fails to parse is marked invalid."""
    repo = _setup_repo(tmp_path)
    p = repo / "runs" / "broken.json"
    p.write_text("{this is not json")

    claims = [{
        "claim_id": "L0-broken",
        "level": 0,
        "statement": "evidence file is broken JSON",
        "required_evidence": ["runs/broken.json"],
    }]
    [c] = cl_mod.evaluate(claims, repo)
    assert c.status == "unsupported"
    assert c.failure_reason == "evidence_invalid"
    assert "runs/broken.json" in c.invalid_evidence


def test_claim_csv_with_only_header_downgrades(tmp_path: Path) -> None:
    """A required_evidence .csv that has a header but no data rows is invalid."""
    repo = _setup_repo(tmp_path)
    p = repo / "runs" / "header_only.csv"
    p.write_text("col_a,col_b\n")

    claims = [{
        "claim_id": "L0-headeronly",
        "level": 0,
        "statement": "evidence csv has only a header",
        "required_evidence": ["runs/header_only.csv"],
    }]
    [c] = cl_mod.evaluate(claims, repo)
    assert c.status == "unsupported"
    assert c.failure_reason == "evidence_invalid"


# --------------------------------------------------------------------------- #
# 4. Mixed: some evidence missing, some present-and-valid -> partial          #
# --------------------------------------------------------------------------- #


def test_claim_partial_when_some_missing_some_valid(tmp_path: Path) -> None:
    """A claim that lists two evidence files, where one exists & parses and
    the other is missing, must be marked partial (not unsupported)."""
    repo = _setup_repo(tmp_path)
    valid = repo / "runs" / "valid.json"
    valid.write_text(json.dumps({"x": 1}))

    claims = [{
        "claim_id": "L1-mixed",
        "level": 1,
        "statement": "one good, one missing",
        "required_evidence": ["runs/valid.json", "runs/missing.json"],
    }]
    [c] = cl_mod.evaluate(claims, repo)
    assert c.status == "partial"
    assert c.failure_reason == "missing_evidence"
    assert c.found_evidence == ["runs/valid.json"]
    assert c.missing_evidence == ["runs/missing.json"]


def test_claim_supported_when_all_evidence_valid(tmp_path: Path) -> None:
    """A claim with one valid JSON evidence file is supported, no failure_reason."""
    repo = _setup_repo(tmp_path)
    p = repo / "runs" / "good.json"
    p.write_text(json.dumps({"x": 1}))

    claims = [{
        "claim_id": "L1-good",
        "level": 1,
        "statement": "valid evidence",
        "required_evidence": ["runs/good.json"],
    }]
    [c] = cl_mod.evaluate(claims, repo)
    assert c.status == "supported"
    assert c.failure_reason is None
    assert c.invalid_evidence == []


# --------------------------------------------------------------------------- #
# Standalone runner                                                           #
# --------------------------------------------------------------------------- #


if __name__ == "__main__":
    import tempfile, traceback
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    n_pass = n_fail = 0
    for t in tests:
        with tempfile.TemporaryDirectory() as td:
            try:
                t(Path(td))
                print(f"PASS  {t.__name__}")
                n_pass += 1
            except AssertionError as exc:
                print(f"FAIL  {t.__name__}: {exc}")
                n_fail += 1
            except Exception:  # noqa: BLE001
                print(f"ERROR {t.__name__}:")
                traceback.print_exc()
                n_fail += 1
    print(f"\n{n_pass} passed, {n_fail} failed, {len(tests)} total")
    sys.exit(0 if n_fail == 0 else 1)
