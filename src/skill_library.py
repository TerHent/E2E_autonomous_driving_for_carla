"""Tool-conditioned Skill & Maneuver Library for tactical driving decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from src.schemas import SceneState
from src.tactical_tools import summarize_scene_tools


@dataclass(frozen=True)
class ManeuverSkill:
    name: str
    trigger_summary: str
    guidance: List[str]


SKILL_CATALOG: Dict[str, ManeuverSkill] = {
    "emergency_braking": ManeuverSkill(
        name="emergency_braking",
        trigger_summary="Immediate forward collision hazard (low TTC or close obstacle).",
        guidance=[
            "Choose 'decelerate' immediately; never choose 'accelerate' or blind lane changes.",
            "Only consider a lane change if TTC > 2.0s and the target lane is confirmed free.",
        ],
    ),
    "obey_traffic_signs": ManeuverSkill(
        name="obey_traffic_signs",
        trigger_summary="Red/yellow traffic light or crosswalk/junction ahead.",
        guidance=[
            "If traffic_light.must_stop is true, choose 'decelerate' (or 'idle' only if already stopping).",
            "Do not initiate lane changes inside or immediately before a signalized junction.",
        ],
    ),
    "overtaking": ManeuverSkill(
        name="overtaking",
        trigger_summary="Slower lead vehicle ahead in ego lane.",
        guidance=[
            "Check left_lane.is_free; only choose 'lane_change_left' if permitted and clear.",
            "If left lane is blocked or disallowed, choose 'decelerate' or 'idle' to follow safely.",
        ],
    ),
    "merging": ManeuverSkill(
        name="merging",
        trigger_summary="Route window targets an adjacent lane or upcoming turn.",
        guidance=[
            "If target_lane_id differs from ego.lane_id, prefer moving toward target_lane_id when that lane is free.",
            "Match speed smoothly before merging; never force a lane change into a blocked gap.",
        ],
    ),
    "giving_way": ManeuverSkill(
        name="giving_way",
        trigger_summary="Desired adjacent lane is currently occupied or has fast rear traffic.",
        guidance=[
            "Yield to traffic in the target lane by choosing 'idle' or 'decelerate' until a safe gap opens.",
        ],
    ),
}


def select_skills(
    scene: SceneState,
    tools_summary: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Select relevant maneuver skills conditioned on SceneState and tool outputs."""
    tools = tools_summary if tools_summary is not None else summarize_scene_tools(scene)
    ttc = tools["ttc_ego_lane"]
    tl = tools["traffic_light"]
    left = tools["left_lane"]
    right = tools["right_lane"]

    selected: List[str] = []

    gap = ttc["gap_m"]
    ttc_s = ttc["ttc_s"]
    if (ttc_s is not None and ttc_s < 2.5) or (gap is not None and gap < 15.0):
        selected.append("emergency_braking")

    event_kinds = {ev.kind for ev in scene.route_window.upcoming_events}
    if tl["must_stop"] or tl["state"] in ("red", "yellow") or bool(event_kinds & {"junction", "crosswalk"}):
        selected.append("obey_traffic_signs")

    want_merge = (
        scene.route_window.target_lane_id != scene.ego.lane_id
        or bool(event_kinds & {"turn_left", "turn_right"})
    )
    if want_merge:
        selected.append("merging")

    want_overtake = (
        not want_merge
        and gap is not None
        and gap < 30.0
        and ttc["closing_speed_mps"] > 0.5
    )
    if want_overtake:
        selected.append("overtaking")

    if (want_merge or want_overtake) and (not left["is_free"] and not right["is_free"]):
        selected.append("giving_way")

    return [asdict(SKILL_CATALOG[name]) for name in selected]
