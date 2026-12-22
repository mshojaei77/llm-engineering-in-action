from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Scenario:
    use_case: str
    monthly_requests: int
    avg_input_tokens: int
    avg_output_tokens: int
    retry_rate: float
    cache_hit_rate: float
    cache_discount: float
    max_latency_seconds: float
    required_context_tokens: int
    privacy_requirement: str
    gpu_operations_experience: bool


@dataclass
class Candidate:
    name: str
    provider: str
    access_mode: str
    model_family: str
    quality_score: float
    ttft_seconds: float
    output_tokens_per_second: float
    input_price_per_million: float
    output_price_per_million: float
    context_window_tokens: int
    privacy_level: str
    operational_burden: str
    migration_difficulty: str
    notes: str


PRIVACY_RANK = {
    "basic_controls": 1,
    "enterprise_controls": 2,
    "on_prem": 3,
}

RISK_ORDER = ["low", "medium", "high"]


def load_scenario(path: Path) -> Scenario:
    return Scenario(**json.loads(path.read_text(encoding="utf-8")))


def load_candidates(path: Path) -> list[Candidate]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        return [
            Candidate(
                name=row["name"],
                provider=row["provider"],
                access_mode=row["access_mode"],
                model_family=row["model_family"],
                quality_score=float(row["quality_score"]),
                ttft_seconds=float(row["ttft_seconds"]),
                output_tokens_per_second=float(row["output_tokens_per_second"]),
                input_price_per_million=float(row["input_price_per_million"]),
                output_price_per_million=float(row["output_price_per_million"]),
                context_window_tokens=int(row["context_window_tokens"]),
                privacy_level=row["privacy_level"],
                operational_burden=row["operational_burden"],
                migration_difficulty=row["migration_difficulty"],
                notes=row["notes"],
            )
            for row in rows
        ]


def estimate_monthly_cost(candidate: Candidate, scenario: Scenario) -> float:
    effective_input_tokens = scenario.avg_input_tokens * (
        1 - scenario.cache_hit_rate * scenario.cache_discount
    )
    per_request_input = (
        effective_input_tokens / 1_000_000
    ) * candidate.input_price_per_million
    per_request_output = (
        scenario.avg_output_tokens / 1_000_000
    ) * candidate.output_price_per_million
    per_request = (per_request_input + per_request_output) * (1 + scenario.retry_rate)
    return per_request * scenario.monthly_requests


def latency_risk(candidate: Candidate, scenario: Scenario) -> str:
    if candidate.ttft_seconds <= scenario.max_latency_seconds / 2:
        return "low"
    if candidate.ttft_seconds <= scenario.max_latency_seconds:
        return "medium"
    return "high"


def cost_risk(candidate: Candidate, scenario: Scenario) -> str:
    monthly_cost = estimate_monthly_cost(candidate, scenario)
    if monthly_cost <= 100:
        return "low"
    if monthly_cost <= 500:
        return "medium"
    return "high"


def privacy_risk(candidate: Candidate, scenario: Scenario) -> str:
    if candidate.privacy_level == "on_prem":
        return "low"

    required_rank = PRIVACY_RANK.get(scenario.privacy_requirement, 2)
    candidate_rank = PRIVACY_RANK.get(candidate.privacy_level, 0)
    if candidate_rank >= required_rank:
        return "low"
    if candidate_rank + 1 == required_rank:
        return "medium"
    return "high"


def task_fit(candidate: Candidate, scenario: Scenario) -> str:
    if candidate.context_window_tokens < scenario.required_context_tokens:
        return "weak"
    if candidate.quality_score >= 8.3:
        return "strong"
    if candidate.quality_score >= 7.5:
        return "good"
    return "acceptable"


def score_candidate(candidate: Candidate, scenario: Scenario) -> float:
    score = candidate.quality_score * 2
    score -= RISK_ORDER.index(latency_risk(candidate, scenario)) * 1.0
    score -= RISK_ORDER.index(cost_risk(candidate, scenario)) * 1.0
    score -= RISK_ORDER.index(privacy_risk(candidate, scenario)) * 1.5
    score -= RISK_ORDER.index(candidate.operational_burden) * 0.8
    score -= RISK_ORDER.index(candidate.migration_difficulty) * 0.5
    if candidate.context_window_tokens < scenario.required_context_tokens:
        score -= 3.0
    if not scenario.gpu_operations_experience and candidate.access_mode == "self_hosted":
        score -= 3.0
    return score


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    row_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, divider, *row_lines])


def build_comparison(candidates: list[Candidate], scenario: Scenario) -> list[dict]:
    results = []
    for candidate in candidates:
        results.append(
            {
                "candidate": candidate,
                "monthly_cost": estimate_monthly_cost(candidate, scenario),
                "latency_risk": latency_risk(candidate, scenario),
                "cost_risk": cost_risk(candidate, scenario),
                "privacy_risk": privacy_risk(candidate, scenario),
                "task_fit": task_fit(candidate, scenario),
                "score": score_candidate(candidate, scenario),
            }
        )
    return sorted(results, key=lambda item: item["score"], reverse=True)


def write_summary(results: list[dict], scenario: Scenario, output_dir: Path) -> Path:
    rows = []
    for result in results:
        candidate = result["candidate"]
        rows.append(
            [
                candidate.name,
                candidate.provider,
                candidate.access_mode,
                result["task_fit"],
                f"${result['monthly_cost']:.2f}",
                result["latency_risk"],
                result["cost_risk"],
                result["privacy_risk"],
                candidate.operational_burden,
                candidate.migration_difficulty,
            ]
        )

    content = [
        "# Chapter 02 Model Comparison",
        "",
        f"Use case: {scenario.use_case}",
        "",
        markdown_table(
            [
                "Candidate",
                "Provider",
                "Access",
                "Task Fit",
                "Est. Monthly Cost",
                "Latency Risk",
                "Cost Risk",
                "Privacy Risk",
                "Operational Burden",
                "Migration Difficulty",
            ],
            rows,
        ),
        "",
    ]
    target = output_dir / "comparison.md"
    target.write_text("\n".join(content), encoding="utf-8")
    return target


def write_mdr(results: list[dict], scenario: Scenario, output_dir: Path) -> Path:
    default = results[0]["candidate"]
    fallback = results[1]["candidate"] if len(results) > 1 else results[0]["candidate"]

    content = f"""# Model Decision Record

## Decision

Use `{default.name}` through `{default.provider}` as the default model for `{scenario.use_case}`.
Use `{fallback.name}` as the fallback path.

## Context

- Monthly requests: {scenario.monthly_requests}
- Average input tokens: {scenario.avg_input_tokens}
- Average output tokens: {scenario.avg_output_tokens}
- Latency target: {scenario.max_latency_seconds} seconds TTFT ceiling
- Required context: {scenario.required_context_tokens} tokens
- Privacy requirement: {scenario.privacy_requirement}
- GPU operations experience available: {scenario.gpu_operations_experience}

## Candidates

{markdown_table(
    ["Candidate", "Provider", "Access", "Task Fit", "Score"],
    [
        [
            item["candidate"].name,
            item["candidate"].provider,
            item["candidate"].access_mode,
            item["task_fit"],
            f"{item['score']:.2f}",
        ]
        for item in results
    ],
)}

## Decision Rationale

- `{default.name}` has the highest composite score under the current assumptions.
- Estimated monthly cost is `${results[0]['monthly_cost']:.2f}` with the configured retry and cache assumptions.
- Latency risk is `{results[0]['latency_risk']}` and privacy risk is `{results[0]['privacy_risk']}`.
- `{fallback.name}` is the backup path if the default provider degrades, throttles, or changes price.

## What This Does Not Prove

- Leaderboard data does not prove quality on your own prompts or documents.
- Estimated token costs do not include tool loops, human escalation, or malformed-output repair.
- Privacy and enterprise controls still need legal and security review.

## Review Trigger

Reevaluate after a material price change, a model deprecation, a quality regression on the golden dataset, or a volume increase that changes the economics of self-hosting.
"""
    target = output_dir / "model-decision-record.md"
    target.write_text(content, encoding="utf-8")
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a comparison table and model decision record draft."
    )
    parser.add_argument(
        "--scenario",
        default="scenario.example.json",
        help="Path to the scenario JSON file.",
    )
    parser.add_argument(
        "--candidates",
        default="candidates.example.csv",
        help="Path to the candidates CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        default="build",
        help="Directory for generated markdown files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenario = load_scenario(Path(args.scenario))
    candidates = load_candidates(Path(args.candidates))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = build_comparison(candidates, scenario)
    summary_path = write_summary(results, scenario, output_dir)
    mdr_path = write_mdr(results, scenario, output_dir)

    print(f"Wrote {summary_path}")
    print(f"Wrote {mdr_path}")


if __name__ == "__main__":
    main()
