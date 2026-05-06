"""``python -m boundary_audit`` CLI.

Subcommands:

* ``validate <spec.yaml>`` --- validate a spec against the pydantic schema.
  Exit code 0 on success, 1 on validation failure (with field-level errors
  printed to stderr). Pass ``--json`` to emit a machine-readable error
  payload instead of the default human-readable summary.

* ``schema [--out PATH]`` --- (re)emit the JSON Schema for the spec.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_validate(args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from boundary_audit.spec import validate_file

    try:
        spec = validate_file(args.path)
    except ValidationError as exc:
        if args.json:
            print(json.dumps({"ok": False, "errors": exc.errors()}, indent=2))
        else:
            print(f"INVALID spec: {args.path}", file=sys.stderr)
            for err in exc.errors():
                loc = ".".join(str(x) for x in err["loc"])
                print(f"  {loc}: {err['msg']}  ({err['type']})", file=sys.stderr)
        return 1
    except Exception as exc:  # parse error, missing file, etc.
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"INVALID spec: {args.path}\n  {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({
            "ok": True,
            "benchmark": spec.benchmark.name,
            "n_assets": len(spec.assets),
            "n_claims": len(spec.claims),
            "n_slice_evidence": len(spec.slice_evidence),
        }, indent=2))
    else:
        print(
            f"OK   {args.path}  "
            f"benchmark={spec.benchmark.name!r}  "
            f"assets={len(spec.assets)}  "
            f"claims={len(spec.claims)}  "
            f"slice_evidence={len(spec.slice_evidence)}"
        )
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    from boundary_audit.spec import json_schema

    schema = json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "boundary_audit/v1 spec"
    schema["description"] = (
        "Schema for benchmark boundary-audit YAML/JSON specs consumed by "
        "boundary_audit.audit.run"
    )
    payload = json.dumps(schema, indent=2, sort_keys=False)
    if args.out:
        Path(args.out).write_text(payload)
        print(f"wrote {args.out}")
    else:
        print(payload)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="boundary_audit",
        description="Benchmark boundary audit CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate a YAML/JSON spec against the schema.")
    p_val.add_argument("path", type=Path, help="Path to the spec file.")
    p_val.add_argument("--json", action="store_true",
                       help="Emit a machine-readable JSON result instead of a human summary.")
    p_val.set_defaults(func=_cmd_validate)

    p_sch = sub.add_parser("schema", help="(Re)emit the JSON Schema for the spec.")
    p_sch.add_argument("--out", type=Path, default=None,
                       help="Optional output path. Defaults to stdout.")
    p_sch.set_defaults(func=_cmd_schema)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
