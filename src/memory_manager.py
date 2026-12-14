"""Hybrid structured Experience & Memory Manager for tactical driving decisions.

Combines:
1. Episodic memory with categorical semantic tags + weighted L2 kinematic similarity.
2. Long-term lessons (e.g., rectified mistakes written by the Reflection Loop).
3. Stateful working memory (active driving intention & user preferences).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.schemas import SceneState
from src.tactical_tools import summarize_scene_tools

# Weights for normalized 6D kinematic vector:
# [ego_speed, lead_gap, lead_ttc, left_free, right_free, lane_delta]
DEFAULT_KINEMATIC_WEIGHTS = (1.0, 1.5, 2.0, 1.2, 1.2, 1.5)


@dataclass(frozen=True)
class MemoryEntry:
    entry_id: str
    scenario_id: str
    tags: List[str]
    kinematics: List[float]
    scene_summary: str
    action: str
    rationale: str
    lesson: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MemoryEntry:
        return cls(
            entry_id=data["entry_id"],
            scenario_id=data["scenario_id"],
            tags=list(data["tags"]),
            kinematics=[float(v) for v in data["kinematics"]],
            scene_summary=data["scene_summary"],
            action=data["action"],
            rationale=data["rationale"],
            lesson=data.get("lesson"),
        )


@dataclass
class DrivingContextState:
    """Working memory tracking user preferences and active driving intention."""

    driving_style: str = "normal"  # "cautious" | "normal" | "assertive"
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    active_intention: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "driving_style": self.driving_style,
            "user_preferences": dict(self.user_preferences),
            "active_intention": self.active_intention,
        }


ScorerFn = Callable[[List[str], List[float], MemoryEntry], float]


def extract_memory_signature(
    scene: SceneState,
    tools_summary: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[float], str]:
    """Extract (semantic_tags, normalized_kinematics, summary) from SceneState."""
    tools = tools_summary if tools_summary is not None else summarize_scene_tools(scene)
    ttc_info = tools["ttc_ego_lane"]
    tl_info = tools["traffic_light"]
    left_info = tools["left_lane"]
    right_info = tools["right_lane"]

    tags = [f"light:{tl_info['state']}"]
    if tl_info["must_stop"]:
        tags.append("must_stop")
    tags.append("left:free" if left_info["is_free"] else "left:blocked")
    tags.append("right:free" if right_info["is_free"] else "right:blocked")

    for ev in scene.route_window.upcoming_events:
        tags.append(f"event:{ev.kind}")

    lane_delta = scene.route_window.target_lane_id - scene.ego.lane_id
    if lane_delta < 0:
        tags.append("route:merge_right")
    elif lane_delta > 0:
        tags.append("route:merge_left")

    nearby_kinds = sorted(
        {a.kind for a in scene.actors if -15.0 <= a.x_m <= 35.0}
    )
    for kind in nearby_kinds:
        tags.append(f"actor:{kind}")

    gap = ttc_info["gap_m"]
    ttc_s = ttc_info["ttc_s"]
    norm_speed = min(scene.ego.speed_mps / 15.0, 1.5)
    norm_gap = 1.0 if gap is None else min(max(gap, 0.0) / 60.0, 1.0)
    norm_ttc = 1.0 if (ttc_s is None or not math.isfinite(ttc_s)) else min(max(ttc_s, 0.0) / 10.0, 1.0)
    norm_left = 1.0 if left_info["is_free"] else 0.0
    norm_right = 1.0 if right_info["is_free"] else 0.0
    norm_delta = max(-1.0, min(1.0, float(lane_delta)))

    kinematics = [
        round(norm_speed, 3),
        round(norm_gap, 3),
        round(norm_ttc, 3),
        norm_left,
        norm_right,
        norm_delta,
    ]
    summary = (
        f"speed={scene.ego.speed_mps:.1f}m/s, light={tl_info['state']}, "
        f"gap={gap}m, ttc={ttc_s}s, left_free={left_info['is_free']}, "
        f"right_free={right_info['is_free']}, target_lane={scene.route_window.target_lane_id}"
    )
    return sorted(set(tags)), kinematics, summary


def hybrid_similarity(
    query_tags: List[str],
    query_kin: List[float],
    entry: MemoryEntry,
    weights: Tuple[float, ...] = DEFAULT_KINEMATIC_WEIGHTS,
) -> float:
    """Combine tag Jaccard similarity with weighted L2 kinematic similarity in [0, 1]."""
    q_set, e_set = set(query_tags), set(entry.tags)
    union = q_set | e_set
    jaccard = len(q_set & e_set) / len(union) if union else 0.0

    sq_sum = sum(
        w * ((a - b) ** 2) for w, a, b in zip(weights, query_kin, entry.kinematics)
    )
    kin_sim = math.exp(-math.sqrt(sq_sum))
    return round(0.55 * jaccard + 0.45 * kin_sim, 4)


def is_notable_scene(
    scene: SceneState,
    safety_allowed: bool = True,
    tools_summary: Optional[Dict[str, Any]] = None,
) -> bool:
    """Return True when a scene is an edge case or maneuver worth storing in memory."""
    if not safety_allowed:
        return True
    tools = tools_summary if tools_summary is not None else summarize_scene_tools(scene)
    ttc_info = tools["ttc_ego_lane"]
    tl_info = tools["traffic_light"]
    gap = ttc_info["gap_m"]
    ttc_s = ttc_info["ttc_s"]

    if tl_info["must_stop"]:
        return True
    if (ttc_s is not None and math.isfinite(ttc_s) and ttc_s < 3.0) or (
        gap is not None and gap < 22.0
    ):
        return True
    if scene.route_window.target_lane_id != scene.ego.lane_id:
        return True
    if any(a.kind in ("pedestrian", "cyclist") and -5.0 <= a.x_m <= 30.0 for a in scene.actors):
        return True
    return False


class ExperienceMemory:
    """Stores and retrieves past driving experiences plus active driving state."""

    def __init__(
        self,
        store_path: Optional[Path] = None,
        state: Optional[DrivingContextState] = None,
        scorer: ScorerFn = hybrid_similarity,
    ) -> None:
        self.store_path = store_path
        self.state = state if state is not None else DrivingContextState()
        self.scorer = scorer
        self.entries: List[MemoryEntry] = []
        if self.store_path is not None and self.store_path.exists():
            self._load()

    def _load(self) -> None:
        assert self.store_path is not None
        for line in self.store_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                self.entries.append(MemoryEntry.from_dict(json.loads(line)))

    def add_experience(
        self,
        scene: SceneState,
        action: str,
        rationale: str,
        lesson: Optional[str] = None,
        tools_summary: Optional[Dict[str, Any]] = None,
        deduplicate: bool = True,
        dedup_threshold: float = 0.92,
    ) -> Optional[MemoryEntry]:
        tags, kinematics, summary = extract_memory_signature(scene, tools_summary)
        if deduplicate:
            for existing in self.entries:
                if existing.action != action:
                    continue
                if lesson and existing.lesson != lesson:
                    continue
                if self.scorer(tags, kinematics, existing) >= dedup_threshold:
                    return None

        entry = MemoryEntry(
            entry_id=f"mem_{len(self.entries) + 1:04d}",
            scenario_id=scene.scenario_id,
            tags=tags,
            kinematics=kinematics,
            scene_summary=summary,
            action=action,
            rationale=rationale,
            lesson=lesson,
        )
        self.entries.append(entry)
        if self.store_path is not None:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            with self.store_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry.to_dict()) + "\n")
        return entry

    def retrieve(
        self,
        scene: SceneState,
        k: int = 2,
        tools_summary: Optional[Dict[str, Any]] = None,
        exclude_scenario_id: Optional[str] = None,
        min_score: float = 0.0,
    ) -> List[Dict[str, Any]]:
        if not self.entries or k <= 0:
            return []

        q_tags, q_kin, _ = extract_memory_signature(scene, tools_summary)
        scored: List[Tuple[float, MemoryEntry]] = []
        for entry in self.entries:
            if exclude_scenario_id and entry.scenario_id == exclude_scenario_id:
                continue
            score = self.scorer(q_tags, q_kin, entry)
            if score >= min_score:
                scored.append((score, entry))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        results: List[Dict[str, Any]] = []
        for score, entry in scored[:k]:
            item: Dict[str, Any] = {
                "scenario_id": entry.scenario_id,
                "similarity": score,
                "scene_summary": entry.scene_summary,
                "action": entry.action,
                "rationale": entry.rationale,
            }
            if entry.lesson:
                item["lesson"] = entry.lesson
            results.append(item)
        return results

    def get_working_memory(self) -> Dict[str, Any]:
        return self.state.to_dict()

    def update_intention(self, action: str, scene: SceneState) -> None:
        if action in ("lane_change_left", "lane_change_right"):
            self.state.active_intention = f"executing_{action}"
        elif action == "decelerate":
            self.state.active_intention = "yielding_or_stopping"
        elif scene.route_window.target_lane_id != scene.ego.lane_id:
            self.state.active_intention = f"preparing_merge_to_lane_{scene.route_window.target_lane_id}"
        else:
            self.state.active_intention = "cruising_in_lane"
