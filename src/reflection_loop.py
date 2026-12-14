"""Post-episode Reflection Loop: diagnoses DecisionLog vetoes/failures into Memory lessons."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.memory_manager import ExperienceMemory
from src.scenarios import build_all_scenarios
from src.schemas import SceneState
from src.tactical_planner import LLMClient

REFLECTION_SYSTEM_PROMPT = (
    "You diagnose autonomous driving decision mistakes after an episode. "
    "Given the scene, the unsafe/suboptimal proposed action, and the safety verdict, "
    "write a concise 1-sentence reusable driving lesson so the agent avoids repeating it. "
    "Respond with plain text (1 sentence only)."
)


@dataclass(frozen=True)
class ReflectionReport:
    total_decisions: int
    vetoed_count: int
    lessons_added: int
    duplicates_skipped: int
    unmatched_scenes: int
    lessons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def diagnose_failure(
    entry: Dict[str, Any],
    scene: SceneState,
    llm_client: Optional[LLMClient] = None,
) -> str:
    """Produce a concise corrective lesson for a vetoed or failed DecisionLog entry."""
    proposed = entry["proposed_action"]
    final_action = entry["final_action"]
    safety_reason = entry["safety_reason"]

    if llm_client is not None:
        prompt = json.dumps(
            {
                "scenario_id": scene.scenario_id,
                "description": scene.description,
                "proposed_action": proposed,
                "llm_rationale": entry.get("llm_rationale", ""),
                "final_action": final_action,
                "safety_reason": safety_reason,
            },
            indent=2,
        )
        try:
            text = llm_client.complete(REFLECTION_SYSTEM_PROMPT, prompt).strip()
            if text:
                return text
        except Exception:
            pass

    return (
        f"Avoid '{proposed}' here because {safety_reason} "
        f"Choose '{final_action}' instead."
    )


def reflect_on_decision_log(
    log_path: Path,
    memory: ExperienceMemory,
    scenes_by_key: Optional[Dict[Tuple[str, float], SceneState]] = None,
    scenes_by_id: Optional[Dict[str, SceneState]] = None,
    llm_client: Optional[LLMClient] = None,
) -> ReflectionReport:
    """Scan a DecisionLog JSONL for vetoes, diagnose each, and store deduplicated lessons."""
    by_id = (
        dict(scenes_by_id)
        if scenes_by_id is not None
        else {c.scene.scenario_id: c.scene for c in build_all_scenarios()}
    )
    by_key = dict(scenes_by_key) if scenes_by_key is not None else {}

    total = 0
    vetoed = 0
    added = 0
    skipped = 0
    unmatched = 0
    lessons: List[str] = []

    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        total += 1
        entry = json.loads(raw_line)
        if entry.get("safety_allowed", True):
            continue

        vetoed += 1
        sid = str(entry["scenario_id"])
        ts = float(entry["timestamp_s"])
        scene = by_key.get((sid, ts)) or by_id.get(sid)
        if scene is None:
            unmatched += 1
            continue

        lesson = diagnose_failure(entry, scene, llm_client=llm_client)
        stored = memory.add_experience(
            scene=scene,
            action=str(entry["final_action"]),
            rationale=str(entry["safety_reason"]),
            lesson=lesson,
            deduplicate=True,
        )
        if stored is None:
            skipped += 1
        else:
            added += 1
            lessons.append(lesson)

    return ReflectionReport(
        total_decisions=total,
        vetoed_count=vetoed,
        lessons_added=added,
        duplicates_skipped=skipped,
        unmatched_scenes=unmatched,
        lessons=lessons,
    )


def _load_scenes_jsonl(path: Path) -> Dict[Tuple[str, float], SceneState]:
    scenes: Dict[Tuple[str, float], SceneState] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        scene = SceneState.from_dict(json.loads(line))
        scenes[(scene.scenario_id, scene.timestamp_s)] = scene
    return scenes


def main() -> int:
    parser = argparse.ArgumentParser(description="Reflect on a DecisionLog JSONL and update ExperienceMemory.")
    parser.add_argument("decision_log", type=Path, help="Path to DecisionLog .jsonl file.")
    parser.add_argument("--scenes-jsonl", type=Path, default=None, help="Optional recorded SceneState .jsonl.")
    parser.add_argument("--memory-out", type=Path, required=True, help="ExperienceMemory .jsonl store path.")
    args = parser.parse_args()

    scenes_by_key = _load_scenes_jsonl(args.scenes_jsonl) if args.scenes_jsonl else None
    memory = ExperienceMemory(store_path=args.memory_out)
    report = reflect_on_decision_log(
        log_path=args.decision_log,
        memory=memory,
        scenes_by_key=scenes_by_key,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
