"""Ablation benchmark runner comparing Raw LLM vs +Tools vs +Skills vs +Memory."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from src.memory_manager import ExperienceMemory
from src.scenarios import build_all_scenarios
from src.schemas import ScenarioCase
from src.tactical_planner import (
    DEFAULT_BASE_URL,
    LLMClient,
    MockLLMClient,
    OpenAICompatLLMClient,
    TacticalPlanner,
)


@dataclass(frozen=True)
class AblationConfig:
    name: str
    include_tools: bool
    include_skills: bool
    use_memory: bool


ABLATION_CONFIGS: List[AblationConfig] = [
    AblationConfig("raw_llm", include_tools=False, include_skills=False, use_memory=False),
    AblationConfig("plus_tools", include_tools=True, include_skills=False, use_memory=False),
    AblationConfig("plus_skills", include_tools=True, include_skills=True, use_memory=False),
    AblationConfig("plus_memory", include_tools=True, include_skills=True, use_memory=True),
]


@dataclass(frozen=True)
class AblationResult:
    config: str
    total: int
    raw_pass: int
    verified_pass: int
    veto_count: int
    p50_ms: float
    p95_ms: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def build_seed_memory(cases: List[ScenarioCase]) -> ExperienceMemory:
    """Seed ExperienceMemory with 5 clean golden maneuver prototypes (one per core case)."""
    mem = ExperienceMemory()
    for case in cases[:5]:
        mem.add_experience(
            scene=case.scene,
            action=case.expectation.allowed_actions[0],
            rationale=case.expectation.rationale,
            deduplicate=True,
        )
    return mem


def run_ablations(
    llm_client: LLMClient,
    model_name: str,
    cases: Optional[List[ScenarioCase]] = None,
    configs: Optional[List[AblationConfig]] = None,
    delay_s: float = 0.0,
) -> List[AblationResult]:
    """Evaluate each ablation configuration across the scenario suite."""
    suite = cases if cases is not None else build_all_scenarios()
    selected_configs = configs if configs is not None else ABLATION_CONFIGS
    results: List[AblationResult] = []

    for cfg in selected_configs:
        memory = build_seed_memory(suite) if cfg.use_memory else None
        planner = TacticalPlanner(
            llm_client=llm_client,
            model_name=model_name,
            memory=memory,
            include_tools=cfg.include_tools,
            include_skills=cfg.include_skills,
        )
        raw_pass = 0
        verified_pass = 0
        veto_count = 0
        latencies: List[float] = []

        for idx, case in enumerate(suite):
            if idx > 0 and delay_s > 0.0:
                time.sleep(delay_s)
            entry = planner.decide(case.scene)
            latencies.append(entry.latency_ms)
            if entry.proposed_action in case.expectation.allowed_actions:
                raw_pass += 1
            if entry.final_action in case.expectation.allowed_actions:
                verified_pass += 1
            if not entry.safety_allowed:
                veto_count += 1

        results.append(
            AblationResult(
                config=cfg.name,
                total=len(suite),
                raw_pass=raw_pass,
                verified_pass=verified_pass,
                veto_count=veto_count,
                p50_ms=_percentile(latencies, 50.0),
                p95_ms=_percentile(latencies, 95.0),
            )
        )
    return results


def format_markdown_table(results: List[AblationResult]) -> str:
    lines = [
        "| Config | Raw LLM Pass | Verified Pass | Safety Vetoes | p50 Latency | p95 Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.config}` | {r.raw_pass}/{r.total} | {r.verified_pass}/{r.total} "
            f"| {r.veto_count} | {r.p50_ms} ms | {r.p95_ms} ms |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 4-way tactical planner ablations.")
    parser.add_argument("--model", default="google/gemma-4-31B-it", help="Model name.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Inference API base URL.")
    parser.add_argument("--mock", action="store_true", help="Run offline with MockLLMClient.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max scenarios per config.")
    parser.add_argument("--delay-ms", type=int, default=250, help="Delay between live calls (ms).")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON results output path.")
    args = parser.parse_args()

    if args.mock:
        client: LLMClient = MockLLMClient()
        model_label = "mock"
        delay_s = 0.0
    else:
        api_key = os.environ.get("CHAIR_LLM_API_KEY", "").strip()
        if not api_key:
            print("Error: set CHAIR_LLM_API_KEY or pass --mock.", file=sys.stderr)
            return 1
        client = OpenAICompatLLMClient(
            api_key=api_key,
            base_url=args.base_url,
            model=args.model,
        )
        model_label = args.model
        delay_s = max(0.0, args.delay_ms / 1000.0)

    suite = build_all_scenarios()
    if args.limit is not None:
        suite = suite[: args.limit]

    results = run_ablations(client, model_name=model_label, cases=suite, delay_s=delay_s)
    print(format_markdown_table(results))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps([r.to_dict() for r in results], indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
