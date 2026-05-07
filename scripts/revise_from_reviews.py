#!/usr/bin/env python3
"""Create a revision plan from simulated review files."""

from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviews-dir", default="reviews")
    parser.add_argument("--paper", default="main.tex")
    return parser.parse_args()


def main():
    args = parse_args()
    reviews_dir = ROOT / args.reviews_dir
    texts = []
    for path in sorted(reviews_dir.glob("reviewer*.md")):
        texts.append(path.read_text(encoding="utf-8"))
    meta = (reviews_dir / "meta_review.md").read_text(encoding="utf-8")
    _paper = (ROOT / args.paper).read_text(encoding="utf-8")

    must_fix = [
        "State the fallback execution path and missing official checkpoint reproduction in the abstract and setup.",
        "Keep the title and contribution language explicitly benchmark/evaluation oriented, not method oriented.",
        "Ensure the limitations section says the real-data subset is minimal and local.",
    ]
    should_fix = [
        "Emphasize that the main real-data evidence is only at 10% and 25%.",
        "Clarify that smoke-mode evidence is infrastructure evidence, not the basis of the main scientific claim.",
        "Tighten the discussion of practical impact so it remains conditional and local.",
    ]
    optional = [
        "Add a compact reviewer-facing summary of supported versus unsupported claims.",
        "Make figure captions more explicit about seed aggregation and lower-is-better interpretation.",
    ]

    plan = "\n".join(
        [
            "# Revision Plan",
            "",
            "## Must-Fix",
            *[f"- {x}" for x in must_fix],
            "",
            "## Should-Fix",
            *[f"- {x}" for x in should_fix],
            "",
            "## Optional",
            *[f"- {x}" for x in optional],
            "",
        ]
    )
    (ROOT / "notes" / "revision_plan.md").write_text(plan, encoding="utf-8")


if __name__ == "__main__":
    main()
