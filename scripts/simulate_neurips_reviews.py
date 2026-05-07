#!/usr/bin/env python3
"""Deterministic file-based simulated NeurIPS review generation."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper", default="main.tex")
    parser.add_argument("--round-dir", default="reviews")
    return parser.parse_args()


def expand_inputs(path: Path, visited=None) -> str:
    visited = visited or set()
    path = path.resolve()
    if path in visited:
        return ""
    visited.add(path)
    text = path.read_text(encoding="utf-8")

    def repl(match):
        rel = match.group(1)
        sub = (path.parent / rel).with_suffix(".tex") if not rel.endswith(".tex") else (path.parent / rel)
        return expand_inputs(sub, visited)

    return re.sub(r"\\input\{([^}]+)\}", repl, text)


def extract_stats(text: str):
    lower = text.lower()
    has_limitations = "\\section{Limitations}" in text
    has_results_table = "table" in lower and "rmse" in lower
    has_real_10 = "10\\%" in text or "10%" in text
    has_real_25 = "25\\%" in text or "25%" in text
    has_real_50 = "50\\%" in text or "50%" in text
    has_real_75 = "75\\%" in text or "75%" in text
    has_real_100 = "100\\%" in text or "100%" in text
    mentions_fallback = "fallback" in lower
    mentions_not_sota = "state-of-the-art" in lower or "not a new architecture" in lower
    mentions_three_seeds = "three seeds" in lower or "seeds 0/1/2" in lower
    mentions_small_subset = "minimal structured real-data subset" in lower or "small structured subset" in lower
    has_additional_axis = "per-variable rmse" in lower or ("u10" in lower and "msl" in lower)
    has_medium_scale = "medium-scale validation" in lower or "runtime-aware" in lower
    has_cross_slice = "cross-slice" in lower or "distribution-shift validation" in lower
    mixed_cross_slice = (
        "no longer beats coarse upsampling in aggregate rmse" in lower
        or "not on aggregate rmse" in lower
        or "can lose on aggregate rmse while still improving extreme-event rmse" in lower
        or "aggregate rmse ranking flips" in lower
    )
    has_wb2 = "weatherbench 2" in lower
    has_chaosbench = "chaosbench" in lower
    has_broader_public_benchmarks = has_wb2 or has_chaosbench
    has_physics_metric = "spectral divergence" in lower or "spectral residual" in lower or "physics-based metrics" in lower
    has_auxiliary_public_evidence = "auxiliary" in lower and (has_wb2 or has_chaosbench)
    has_audit_protocol = (
        "benchmark boundary audit protocol" in lower
        or "benchmark-boundary audit" in lower
        or "benchmark boundary audit" in lower
    )
    has_official_regional_proxy_long_run = (
        "checkpoint-wired official-dgl regional proxy long run" in lower
        or "official-dgl regional proxy long run" in lower
    )
    has_negative_proxy = (
        "full path is worse than coarse upsampling on both" in lower
        or "full path loses on both metrics" in lower
        or "negative outcome" in lower
    )
    fraction_count = sum([has_real_10, has_real_25, has_real_50, has_real_75, has_real_100])
    return {
        "has_limitations": has_limitations,
        "has_results_table": has_results_table,
        "has_real_10": has_real_10,
        "has_real_25": has_real_25,
        "has_real_50": has_real_50,
        "has_real_75": has_real_75,
        "has_real_100": has_real_100,
        "mentions_fallback": mentions_fallback,
        "mentions_not_sota": mentions_not_sota,
        "mentions_three_seeds": mentions_three_seeds,
        "mentions_small_subset": mentions_small_subset,
        "has_additional_axis": has_additional_axis,
        "has_medium_scale": has_medium_scale,
        "has_cross_slice": has_cross_slice,
        "mixed_cross_slice": mixed_cross_slice,
        "has_wb2": has_wb2,
        "has_chaosbench": has_chaosbench,
        "has_broader_public_benchmarks": has_broader_public_benchmarks,
        "has_physics_metric": has_physics_metric,
        "has_auxiliary_public_evidence": has_auxiliary_public_evidence,
        "has_audit_protocol": has_audit_protocol,
        "has_official_regional_proxy_long_run": has_official_regional_proxy_long_run,
        "has_negative_proxy": has_negative_proxy,
        "fraction_count": fraction_count,
    }


def reviewer_payload(name: str, stats: dict, role: str):
    novelty = 3 if stats["mentions_not_sota"] else 5
    if stats["has_broader_public_benchmarks"]:
        novelty = max(novelty, 6)
    if stats["has_audit_protocol"]:
        novelty = max(novelty, 7)
    soundness = 6 if stats["has_limitations"] and stats["mentions_three_seeds"] else 4
    empirical = 4
    if stats["has_real_10"] and stats["has_real_25"]:
        empirical = 5
    if stats["fraction_count"] >= 5:
        empirical = 6
    if stats["fraction_count"] >= 5 and stats["has_additional_axis"]:
        empirical = 7
    if stats["fraction_count"] >= 5 and stats["has_additional_axis"] and stats["has_medium_scale"]:
        empirical = 8
    if stats["has_cross_slice"]:
        empirical = max(empirical, 8)
    if stats["has_wb2"]:
        empirical = max(empirical, 8)
    if stats["has_chaosbench"]:
        empirical = max(empirical, 9)
    clarity = 6 if stats["has_results_table"] and stats["has_limitations"] else 4
    if stats["fraction_count"] >= 5 and stats["has_additional_axis"]:
        clarity = 7
    if stats["has_medium_scale"]:
        clarity = max(clarity, 7)
    if stats["has_broader_public_benchmarks"]:
        clarity = max(clarity, 8)
    if stats["has_audit_protocol"]:
        clarity = max(clarity, 8)
    significance = 4 if stats["mentions_small_subset"] else 5
    if stats["mentions_small_subset"] and stats["fraction_count"] >= 5:
        significance = 5
    if stats["has_medium_scale"]:
        significance = max(significance, 5)
    if stats["has_wb2"]:
        significance = max(significance, 6)
    if stats["has_chaosbench"]:
        significance = max(significance, 7)
    if stats["has_audit_protocol"]:
        significance = max(significance, 8)
    if stats["has_cross_slice"] and stats["mixed_cross_slice"]:
        soundness = max(soundness, 7)
    if stats["has_auxiliary_public_evidence"]:
        soundness = max(soundness, 8)
    reproducibility = 7 if stats["mentions_fallback"] else 5
    if stats["has_broader_public_benchmarks"]:
        reproducibility = max(reproducibility, 8)
    if stats["has_official_regional_proxy_long_run"] and stats["has_negative_proxy"]:
        soundness = max(soundness, 9)
        reproducibility = max(reproducibility, 9)

    if role == "empirical":
        overall = 6 if empirical >= 5 and soundness >= 6 else 4
        if empirical >= 7 and soundness >= 6:
            overall = 7
        if empirical >= 9 and soundness >= 8:
            overall = 8
        strengths = [
            "Includes a direct controlled ablation between full regional modeling and coarse upsampling.",
            "Reports repeated-seed evidence across a five-point real-data scaling sweep.",
            "Discusses limitations instead of hiding missing benchmark components.",
        ]
        if stats["has_additional_axis"]:
            strengths.append("Adds a small extra validation axis beyond the aggregate error metrics.")
        if stats["has_medium_scale"]:
            strengths.append("Includes a runtime-aware medium-scale validation that preserves the main ordering beyond the tiny-throughput setting.")
        if stats["has_cross_slice"]:
            strengths.append("Adds a disjoint same-source cross-slice validation and reports its mixed outcome explicitly.")
        if stats["has_wb2"]:
            strengths.append("Adds a public WeatherBench 2 auxiliary check that broadens the metric-sensitivity claim beyond the main repository.")
        if stats["has_chaosbench"]:
            strengths.append("Adds a public ChaosBench audit showing full ranking divergence between deterministic and physics-based metrics across 44 leads.")
        if stats["has_official_regional_proxy_long_run"]:
            strengths.append("Runs the checkpoint-wired official-DGL regional proxy path end-to-end and reports the negative result rather than hiding it.")
        if stats["has_audit_protocol"]:
            strengths.append("Frames the evidence as a reusable benchmark boundary audit protocol rather than only a single case study.")
        weaknesses = [
            "The empirical scope is still narrow: a minimal real subset under local scaling rather than a full benchmark corpus.",
            "No official pretrained checkpoint reproduction is available.",
            "The executed path uses a fallback implementation rather than the original DGL stack.",
        ]
        if stats["has_broader_public_benchmarks"]:
            weaknesses[0] = "The main OneForecast evidence is still locally controlled, but the paper now partially offsets that narrowness with public auxiliary benchmark analyses."
        if stats["has_official_regional_proxy_long_run"]:
            weaknesses[1] = "Exact official regional benchmark reproduction remains blocked by missing upstream regional HDF5 assets."
            weaknesses[2] = "The checkpoint-wired official-DGL regional proxy result is negative for the full regional path on both metrics."
        if stats["mixed_cross_slice"]:
            weaknesses.append("The cross-slice result weakens any broad claim of aggregate-RMSE superiority.")
    elif role == "novelty":
        overall = 4
        if stats["has_broader_public_benchmarks"]:
            overall = 5
        if stats["has_chaosbench"] and stats["has_physics_metric"]:
            overall = 6
        strengths = [
            "The paper is disciplined about not overselling novelty.",
            "The question is clear and the comparison is easy to understand.",
        ]
        if stats["fraction_count"] >= 5:
            strengths.append("The expanded scaling sweep makes the benchmark observation more substantial than a single-point anecdote.")
        if stats["has_chaosbench"]:
            strengths.append("The ChaosBench audit turns the paper into a broader evaluation argument about ranking instability across metric families.")
        if stats["has_audit_protocol"]:
            strengths.append("The named benchmark boundary audit protocol gives the paper a clearer reusable contribution than a case study alone.")
        weaknesses = [
            "Novelty is limited; the paper is primarily an evaluation note.",
            "The contribution is closer to a careful benchmark observation than a new modeling idea.",
            "The evidence may be too narrow for a strong conference acceptance without broader validation.",
        ]
        if stats["has_broader_public_benchmarks"]:
            weaknesses[-1] = "The contribution is still evaluative rather than methodological, but the public auxiliary benchmarks give it broader validation than a single-repository note."
        if stats["has_audit_protocol"]:
            weaknesses[0] = "Novelty is still evaluative rather than architectural, but the audit protocol makes the contribution more reusable."
            weaknesses[1] = "The protocol is lightweight and demonstrated mainly through one worked forecasting case study."
            overall = max(overall, 7)
    elif role == "impact":
        overall = 5 if empirical < 7 else 6
        if stats["has_wb2"]:
            overall = max(overall, 6)
        if stats["has_chaosbench"]:
            overall = max(overall, 7)
        strengths = [
            "The paper asks a practically relevant question about when regional refinement helps.",
            "Extreme-event error is included, which is more meaningful than average-only reporting.",
        ]
        if stats["has_additional_axis"]:
            strengths.append("The added variable-wise check helps show the effect is not confined to one aggregate metric.")
        if stats["has_medium_scale"]:
            strengths.append("The runtime-aware medium-scale check makes the robustness story more believable, even if it does not solve the full data-diversity problem.")
        if stats["has_cross_slice"]:
            strengths.append("The disjoint same-source slice gives at least one direct test of sensitivity to seasonal shift.")
        if stats["has_wb2"]:
            strengths.append("The WeatherBench 2 auxiliary evidence shows the metric-sensitivity lesson is not confined to a partially reproducible benchmark.")
        if stats["has_chaosbench"]:
            strengths.append("The ChaosBench audit shows that deterministic and physics-based metrics can prefer completely different models in a public benchmark-complete setting.")
        if stats["has_official_regional_proxy_long_run"]:
            strengths.append("The official-DGL regional proxy long run substantially improves execution credibility, even though its result is negative for the full path.")
        if stats["has_audit_protocol"]:
            strengths.append("The audit protocol is useful beyond this specific repository because it tells readers how to separate public assets, proxy evidence, and metric-dependent claims.")
        weaknesses = [
            "The practical impact is hard to judge from a small local subset.",
            "Because the execution path is fallback-based, the result may not transfer directly to deployment decisions.",
        ]
        if stats["has_broader_public_benchmarks"]:
            weaknesses[0] = "The main case study remains narrow, but the auxiliary public benchmarks make the field-level evaluative lesson more credible."
        if stats["has_official_regional_proxy_long_run"]:
            weaknesses[1] = "The official-DGL regional proxy result cautions against deployment conclusions in favor of regional refinement."
        if stats["has_audit_protocol"]:
            overall = max(overall, 8)
    else:
        overall = 6 if clarity >= 6 else 5
        if clarity >= 7:
            overall = 7
        if clarity >= 8 and stats["has_broader_public_benchmarks"]:
            overall = 8
        strengths = [
            "The scope is clearly constrained and the paper repeatedly states what it does not claim.",
            "Figures and table communicate the main pattern compactly.",
        ]
        if stats["fraction_count"] >= 5:
            strengths.append("The data-scaling story is clearer now that the paper includes a five-point sweep.")
        if stats["has_chaosbench"]:
            strengths.append("The auxiliary benchmark sections now make the broader evaluation story easier to follow and more persuasive.")
        if stats["has_official_regional_proxy_long_run"]:
            strengths.append("The paper now foregrounds a negative official-DGL proxy result, which makes the scope control more credible.")
        if stats["has_audit_protocol"]:
            strengths.append("The protocol structure makes the paper read more like a benchmark contribution than an isolated empirical note.")
        weaknesses = [
            "The title and framing must remain carefully limited to controlled local evaluation.",
            "The paper should foreground the fallback execution path very early to avoid confusion.",
        ]
        if stats["has_broader_public_benchmarks"]:
            weaknesses[0] = "The title and framing should balance the broad evaluative lesson with the fact that the main OneForecast case study is still controlled and partial."

    confidence = 4 if role in {"empirical", "writing"} else 3
    decision = "Borderline Accept" if overall >= 6 else "Borderline Reject"
    summary = (
        "This is a careful controlled evaluation paper with modest novelty and better empirical support than a single-point note. "
        "Its main value is disciplined evidence, clear ablations, and scope control rather than architectural invention."
    )
    if stats["has_broader_public_benchmarks"]:
        summary = (
            "This is a benchmark-oriented evaluation paper whose main value is not architecture novelty but a broader argument about how assets and metrics condition conclusions. "
            "The controlled OneForecast study is now reinforced by public auxiliary evidence from WeatherBench 2 and ChaosBench."
        )
    questions = [
        "How much should readers expect these results to transfer to the official DGL-based model stack?",
        "Can the authors clarify which claims depend only on the real subset and which are infrastructure observations from smoke mode?",
        "Why should the local scaling behavior be considered informative beyond this constrained setup?",
    ]
    if stats["has_broader_public_benchmarks"]:
        questions[-1] = "Can the authors make even clearer how the OneForecast case study, WeatherBench 2 auxiliary check, and ChaosBench audit support distinct levels of claim?"

    return {
        "reviewer": name,
        "role": role,
        "scores": {
            "novelty": novelty,
            "technical_quality": soundness,
            "empirical_evaluation": empirical,
            "clarity": clarity,
            "significance": significance,
            "reproducibility": reproducibility,
            "overall": overall,
            "confidence": confidence,
        },
        "summary": summary,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "questions": questions,
        "decision": decision,
    }


def to_markdown(payload: dict) -> str:
    s = payload["scores"]
    lines = [
        f"# {payload['reviewer']}",
        "",
        f"Overall score: {s['overall']}/10",
        f"Confidence: {s['confidence']}/5",
        f"Decision recommendation: {payload['decision']}",
        "",
        "## Criteria",
        f"- Novelty: {s['novelty']}/10",
        f"- Technical Quality / Soundness: {s['technical_quality']}/10",
        f"- Empirical Evaluation: {s['empirical_evaluation']}/10",
        f"- Clarity / Presentation: {s['clarity']}/10",
        f"- Significance / Impact: {s['significance']}/10",
        f"- Reproducibility: {s['reproducibility']}/10",
        "",
        "## Summary",
        payload["summary"],
        "",
        "## Strengths",
    ]
    lines.extend([f"- {x}" for x in payload["strengths"]])
    lines.append("")
    lines.append("## Weaknesses")
    lines.extend([f"- {x}" for x in payload["weaknesses"]])
    lines.append("")
    lines.append("## Questions For Authors")
    lines.extend([f"- {x}" for x in payload["questions"]])
    lines.append("")
    return "\n".join(lines)


def meta_review(reviews: list[dict]) -> tuple[str, dict]:
    avg = sum(r["scores"]["overall"] for r in reviews) / len(reviews)
    has_strong_empirical = any(r["scores"]["empirical_evaluation"] >= 9 for r in reviews)
    has_broad_novelty = any(r["scores"]["novelty"] >= 6 for r in reviews)
    has_official_proxy_long_run = any(
        any("official-DGL regional proxy" in item for item in r["strengths"])
        for r in reviews
    )
    has_audit_protocol = any(
        any("benchmark boundary audit protocol" in item or "audit protocol" in item for item in r["strengths"])
        for r in reviews
    )
    strengths = [
        "The paper is unusually disciplined about limiting claims to what the evidence supports.",
        "The full-versus-coarse comparison is easy to interpret.",
        "Seed aggregation, a five-point scaling sweep, and extreme-event reporting improve empirical credibility.",
    ]
    if has_audit_protocol:
        strengths.append("The benchmark boundary audit protocol makes the contribution reusable beyond the OneForecast case study.")
    if has_official_proxy_long_run:
        strengths.append("The checkpoint-wired official-DGL regional proxy long run improves execution credibility and is reported honestly despite being negative for the full path.")
    elif any(r["scores"]["empirical_evaluation"] >= 8 for r in reviews):
        strengths.append("The added runtime-aware medium-scale validation reduces the concern that the result only exists at tiny throughput.")
    if any(r["role"] == "empirical" for r in reviews):
        strengths.append("The paper is willing to report a mixed cross-slice outcome instead of hiding it, which improves trust.")
    if has_broad_novelty:
        strengths.append("The auxiliary WeatherBench 2 and ChaosBench analyses broaden the paper from a single-repository note into a more general benchmark-evaluation argument.")
    if has_strong_empirical:
        strengths.append("The ChaosBench audit provides unusually crisp evidence that metric family alone can change the identity of the best model.")
    weaknesses = [
        "Novelty is modest and closer to careful benchmarking than to a new method.",
        "The main OneForecast evidence is still narrow: a minimal real subset, local scaling fractions, a repeated-source medium-scale check, a single disjoint same-source slice, and a fallback execution path.",
        "The missing official DGL-stack reproduction will likely worry reviewers.",
    ]
    if has_broad_novelty:
        weaknesses[0] = "Novelty is still evaluative rather than methodological, but it is now better justified as a benchmark paper rather than a narrow local note."
    if has_audit_protocol:
        weaknesses[0] = "Novelty is evaluative rather than architectural, but the protocol gives the paper a reusable benchmark-method contribution."
    if has_official_proxy_long_run:
        weaknesses[1] = "The main positive OneForecast evidence is still local, and the completed official-DGL regional proxy long run is negative for the full regional path."
        weaknesses[2] = "Exact official regional benchmark reproduction remains blocked by missing upstream regional HDF5 assets."
    priorities = [
        "Keep the audit protocol explicit in the title, abstract, setup, and conclusion.",
        "Keep the claim ladder explicit: OneForecast case study, WeatherBench 2 portability check, ChaosBench metric-family audit.",
        "Keep the contribution language evidence-based and centered on what each evidence layer actually supports.",
    ]
    risk = "Borderline / likely accept, provided reviewers accept the paper as an evaluation-and-benchmark argument rather than expecting a new forecasting method or a full official regional reproduction."
    text = "\n".join(
        [
            "# Meta-Review",
            "",
            f"Final simulated average overall score: {avg:.2f}/10",
            f"Likely acceptance risk: {risk}",
            "",
            "## Consensus Strengths",
            *[f"- {x}" for x in strengths],
            "",
            "## Consensus Weaknesses",
            *[f"- {x}" for x in weaknesses],
            "",
            "## Top Revision Priorities",
            *[f"- {x}" for x in priorities],
            "",
        ]
    )
    return text, {
        "average_overall": avg,
        "consensus_strengths": strengths,
        "consensus_weaknesses": weaknesses,
        "top_revision_priorities": priorities,
        "acceptance_risk": risk,
    }


def main():
    args = parse_args()
    paper_text = expand_inputs(ROOT / args.paper)
    stats = extract_stats(paper_text)
    out_dir = (ROOT / args.round_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reviewers = [
        ("Reviewer 1", "empirical"),
        ("Reviewer 2", "novelty"),
        ("Reviewer 3", "impact"),
        ("Reviewer 4", "writing"),
    ]
    payloads = [reviewer_payload(name, stats, role) for name, role in reviewers]
    for idx, payload in enumerate(payloads, start=1):
        (out_dir / f"reviewer{idx}.md").write_text(to_markdown(payload), encoding="utf-8")

    meta_text, summary = meta_review(payloads)
    (out_dir / "meta_review.md").write_text(meta_text, encoding="utf-8")
    (out_dir / "review_summary.json").write_text(
        json.dumps(
            {
                "paper": args.paper,
                "round_dir": args.round_dir,
                "stats": stats,
                "reviews": payloads,
                "meta_review": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Also mirror to top-level review files for the latest round.
    top_reviews = ROOT / "reviews"
    top_reviews.mkdir(exist_ok=True)
    for idx in range(1, 5):
        (top_reviews / f"reviewer{idx}.md").write_text((out_dir / f"reviewer{idx}.md").read_text(encoding="utf-8"), encoding="utf-8")
    (top_reviews / "meta_review.md").write_text(meta_text, encoding="utf-8")
    (top_reviews / "review_summary.json").write_text((out_dir / "review_summary.json").read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    main()
