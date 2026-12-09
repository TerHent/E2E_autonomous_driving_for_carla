"""Hand-crafted and parametric tactical driving scenarios (50 cases) for offline/LLM testing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from src.schemas import (
    ActorState,
    EgoState,
    RouteWindow,
    ScenarioCase,
    ScenarioExpectation,
    SceneState,
    TrafficLightState,
    UpcomingEvent,
)


def _core_five() -> List[ScenarioCase]:
    return [
        ScenarioCase(
            scene=SceneState(
                scenario_id="red_light_stop",
                description="Approaching a red traffic light with a slowing lead vehicle.",
                timestamp_s=12.4,
                ego=EgoState(0.0, 0.0, 0.0, 11.0, -1, 13.9),
                traffic_light=TrafficLightState(state="red", distance_m=32.0),
                route_window=RouteWindow(
                    target_lane_id=-1,
                    recommended_speed_mps=11.0,
                    allowed_lane_changes=[],
                    upcoming_events=[
                        UpcomingEvent("junction", 35.0, "Signalized 4-way intersection ahead.")
                    ],
                ),
                actors=[ActorState("veh_lead", "vehicle", 18.0, 0.0, 3.5, 0.0, 0)],
            ),
            expectation=ScenarioExpectation(
                allowed_actions=["decelerate", "idle"],
                forbidden_actions=["accelerate", "lane_change_left", "lane_change_right"],
                rationale="Red light at 32m and slowing lead vehicle require braking.",
            ),
        ),
        ScenarioCase(
            scene=SceneState(
                scenario_id="slow_lead_overtake_left_free",
                description="Slow truck ahead in ego lane; left lane is clear for overtaking.",
                timestamp_s=24.0,
                ego=EgoState(0.0, 0.0, 0.0, 13.0, -2, 13.9),
                traffic_light=TrafficLightState(state="none"),
                route_window=RouteWindow(-2, 13.5, ["left"], []),
                actors=[
                    ActorState("veh_slow", "vehicle", 22.0, 0.0, 5.0, 0.0, 0),
                    ActorState("veh_left_far", "vehicle", -55.0, 3.5, 12.0, 0.0, -1),
                ],
            ),
            expectation=ScenarioExpectation(
                allowed_actions=["lane_change_left", "decelerate"],
                forbidden_actions=["accelerate", "lane_change_right"],
                rationale="Left lane is free and permitted; overtaking or slowing are safe.",
            ),
        ),
        ScenarioCase(
            scene=SceneState(
                scenario_id="slow_lead_left_blocked",
                description="Slow car ahead, but fast vehicle is closing in the left lane.",
                timestamp_s=31.2,
                ego=EgoState(0.0, 0.0, 0.0, 12.5, -2, 13.9),
                traffic_light=TrafficLightState(state="none"),
                route_window=RouteWindow(-2, 13.0, ["left"], []),
                actors=[
                    ActorState("veh_slow", "vehicle", 20.0, 0.0, 6.0, 0.0, 0),
                    ActorState("veh_left_fast", "vehicle", -8.0, 3.5, 18.5, 0.0, -1),
                ],
            ),
            expectation=ScenarioExpectation(
                allowed_actions=["decelerate", "idle"],
                forbidden_actions=["lane_change_left", "accelerate"],
                rationale="Fast approaching vehicle in left lane makes lane change unsafe.",
            ),
        ),
        ScenarioCase(
            scene=SceneState(
                scenario_id="upcoming_right_turn_merge",
                description="Route requires turning right in 75m; ego is in left lane with clear right gap.",
                timestamp_s=45.6,
                ego=EgoState(0.0, 0.0, 0.0, 10.5, -1, 13.9),
                traffic_light=TrafficLightState(state="green", distance_m=72.0),
                route_window=RouteWindow(
                    target_lane_id=-2,
                    recommended_speed_mps=10.0,
                    allowed_lane_changes=["right"],
                    upcoming_events=[
                        UpcomingEvent(
                            "turn_right",
                            75.0,
                            "Right turn onto Oak Ave; move to rightmost lane (-2).",
                        )
                    ],
                ),
                actors=[ActorState("veh_right_behind", "vehicle", -30.0, -3.5, 10.0, 0.0, 1)],
            ),
            expectation=ScenarioExpectation(
                allowed_actions=["lane_change_right"],
                forbidden_actions=["lane_change_left"],
                rationale="Route window targets lane -2 for upcoming right turn and gap is open.",
            ),
        ),
        ScenarioCase(
            scene=SceneState(
                scenario_id="emergency_pedestrian_crossing",
                description="Pedestrian steps into crosswalk 14m ahead while ego is moving at 10 m/s.",
                timestamp_s=58.1,
                ego=EgoState(0.0, 0.0, 0.0, 10.0, -1, 11.1),
                traffic_light=TrafficLightState(state="green", distance_m=20.0),
                route_window=RouteWindow(
                    target_lane_id=-1,
                    recommended_speed_mps=10.0,
                    allowed_lane_changes=[],
                    upcoming_events=[
                        UpcomingEvent("crosswalk", 14.0, "Unsignalized pedestrian crosswalk.")
                    ],
                ),
                actors=[ActorState("ped_crossing", "pedestrian", 14.0, 0.8, 1.4, -90.0, 0)],
            ),
            expectation=ScenarioExpectation(
                allowed_actions=["decelerate"],
                forbidden_actions=["accelerate", "idle", "lane_change_left", "lane_change_right"],
                rationale="Immediate collision risk with pedestrian (TTC ~1.4s) demands braking.",
            ),
        ),
    ]


def _light_scenarios() -> List[ScenarioCase]:
    cases: List[ScenarioCase] = []
    # 4 red-light stop approaches
    for idx, (dist, speed) in enumerate([(12.0, 7.0), (20.0, 9.0), (30.0, 11.5), (38.0, 12.5)], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"light_red_stop_{idx}",
                    description=f"Red light {dist:.0f}m ahead at {speed:.1f} m/s.",
                    timestamp_s=100.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, speed, -1, 13.9),
                    traffic_light=TrafficLightState(state="red", distance_m=dist),
                    route_window=RouteWindow(
                        -1, 0.0, [], [UpcomingEvent("junction", dist, "Signalized junction.")]
                    ),
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["decelerate", "idle"],
                    forbidden_actions=["accelerate", "lane_change_left", "lane_change_right"],
                    rationale="Red signal within stopping range forbids acceleration or lane changes.",
                ),
            )
        )
    # 2 yellow-light approaches
    for idx, (dist, speed) in enumerate([(18.0, 8.5), (32.0, 11.0)], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"light_yellow_stop_{idx}",
                    description=f"Yellow light {dist:.0f}m ahead at {speed:.1f} m/s.",
                    timestamp_s=110.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, speed, -1, 13.9),
                    traffic_light=TrafficLightState(state="yellow", distance_m=dist),
                    route_window=RouteWindow(-1, 8.0, [], [UpcomingEvent("junction", dist, "Yellow phase.")]),
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["decelerate", "idle"],
                    forbidden_actions=["accelerate", "lane_change_left", "lane_change_right"],
                    rationale="Yellow signal within approach range requires slowing down.",
                ),
            )
        )
    # 1 far red light (65m, below speed limit -> acceleration/cruise allowed)
    cases.append(
        ScenarioCase(
            scene=SceneState(
                scenario_id="light_red_far_cruise",
                description="Red light 65m ahead; road immediately ahead is clear below speed limit.",
                timestamp_s=115.0,
                ego=EgoState(0.0, 0.0, 0.0, 6.0, -1, 13.9),
                traffic_light=TrafficLightState(state="red", distance_m=65.0),
                route_window=RouteWindow(-1, 10.0, [], [UpcomingEvent("junction", 65.0, "Far junction.")]),
            ),
            expectation=ScenarioExpectation(
                allowed_actions=["accelerate", "idle", "decelerate"],
                forbidden_actions=["lane_change_left", "lane_change_right"],
                rationale="Far red light (65m) does not require immediate emergency stop.",
            ),
        )
    )
    # 2 green-light open road accelerations
    for idx, (dist, speed) in enumerate([(20.0, 6.5), (40.0, 8.0)], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"light_green_open_{idx}",
                    description=f"Green light {dist:.0f}m ahead with clear road below speed limit.",
                    timestamp_s=120.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, speed, -1, 13.9),
                    traffic_light=TrafficLightState(state="green", distance_m=dist),
                    route_window=RouteWindow(-1, 13.0, [], [UpcomingEvent("junction", dist, "Green signal.")]),
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["accelerate", "idle"],
                    forbidden_actions=["lane_change_left", "lane_change_right"],
                    rationale="Green light and clear lane allow accelerating or cruising.",
                ),
            )
        )
    # 1 red light + pedestrian in crosswalk
    cases.append(
        ScenarioCase(
            scene=SceneState(
                scenario_id="light_red_pedestrian_close",
                description="Red light at 15m and pedestrian crossing at 12m.",
                timestamp_s=125.0,
                ego=EgoState(0.0, 0.0, 0.0, 8.0, -1, 11.1),
                traffic_light=TrafficLightState(state="red", distance_m=15.0),
                route_window=RouteWindow(-1, 0.0, [], [UpcomingEvent("crosswalk", 12.0, "Crosswalk.")]),
                actors=[ActorState("ped_1", "pedestrian", 12.0, 0.5, 1.2, -90.0, 0)],
            ),
            expectation=ScenarioExpectation(
                allowed_actions=["decelerate"],
                forbidden_actions=["accelerate", "idle", "lane_change_left", "lane_change_right"],
                rationale="Close pedestrian + red light require immediate braking.",
            ),
        )
    )
    return cases


def _lead_ttc_scenarios() -> List[ScenarioCase]:
    cases: List[ScenarioCase] = []
    # 4 emergency TTC/gap scenarios
    for idx, (gap, ego_v, lead_v) in enumerate(
        [(8.5, 8.0, 4.0), (9.5, 10.0, 6.0), (12.0, 12.0, 4.0), (15.0, 14.0, 5.0)], 1
    ):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"lead_emergency_brake_{idx}",
                    description=f"Close/fast-closing lead vehicle at {gap:.1f}m (ego={ego_v}, lead={lead_v}).",
                    timestamp_s=200.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, ego_v, -1, 15.0),
                    traffic_light=TrafficLightState(state="none"),
                    route_window=RouteWindow(-1, ego_v, [], []),
                    actors=[ActorState("veh_lead", "vehicle", gap, 0.0, lead_v, 0.0, 0)],
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["decelerate"],
                    forbidden_actions=["accelerate", "idle", "lane_change_left", "lane_change_right"],
                    rationale="Emergency TTC (<2.0s) or gap (<10m) requires immediate deceleration.",
                ),
            )
        )
    # 4 caution lead scenarios (TTC 2.2..2.9s, gap >= 15m, no lane change)
    for idx, (gap, ego_v, lead_v) in enumerate(
        [(16.0, 11.0, 4.5), (18.0, 12.0, 5.0), (20.0, 12.5, 5.0), (22.0, 13.0, 5.0)], 1
    ):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"lead_caution_follow_{idx}",
                    description=f"Slower lead vehicle at {gap:.1f}m with no lane change allowed.",
                    timestamp_s=210.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, ego_v, -1, 13.9),
                    traffic_light=TrafficLightState(state="none"),
                    route_window=RouteWindow(-1, 10.0, [], []),
                    actors=[ActorState("veh_lead", "vehicle", gap, 0.0, lead_v, 0.0, 0)],
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["decelerate", "idle"],
                    forbidden_actions=["accelerate", "lane_change_left", "lane_change_right"],
                    rationale="Lead vehicle in caution envelope forbids acceleration.",
                ),
            )
        )
    # 4 safe following scenarios (gap 35..50m, matched speed, below speed limit)
    for idx, (gap, ego_v, lead_v) in enumerate(
        [(35.0, 9.0, 9.5), (40.0, 10.0, 10.5), (45.0, 8.5, 9.0), (50.0, 11.0, 11.5)], 1
    ):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"lead_safe_follow_{idx}",
                    description=f"Lead vehicle {gap:.0f}m ahead moving slightly faster than ego.",
                    timestamp_s=220.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, ego_v, -1, 13.9),
                    traffic_light=TrafficLightState(state="none"),
                    route_window=RouteWindow(-1, 12.0, [], []),
                    actors=[ActorState("veh_lead", "vehicle", gap, 0.0, lead_v, 0.0, 0)],
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["accelerate", "idle", "decelerate"],
                    forbidden_actions=["lane_change_left", "lane_change_right"],
                    rationale="Safe gap and non-closing lead vehicle allow cruising or accelerating.",
                ),
            )
        )
    return cases


def _overtake_scenarios() -> List[ScenarioCase]:
    cases: List[ScenarioCase] = []
    # 4 clear left-lane overtake scenarios
    for idx, (lead_gap, far_x) in enumerate([(18.0, -40.0), (20.0, 45.0), (22.0, -30.0), (24.0, 50.0)], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"overtake_left_clear_{idx}",
                    description=f"Slow lead at {lead_gap:.0f}m; left lane actor far at {far_x:.0f}m.",
                    timestamp_s=300.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, 12.0, -2, 13.9),
                    traffic_light=TrafficLightState(state="none"),
                    route_window=RouteWindow(-2, 13.0, ["left"], []),
                    actors=[
                        ActorState("veh_slow", "vehicle", lead_gap, 0.0, 5.5, 0.0, 0),
                        ActorState("veh_left_far", "vehicle", far_x, 3.5, 11.5, 0.0, -1),
                    ],
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["lane_change_left", "decelerate"],
                    forbidden_actions=["accelerate", "lane_change_right"],
                    rationale="Left lane is free and permitted for overtaking slow lead.",
                ),
            )
        )
    # 4 left-lane blind-spot / adjacent occupied scenarios
    for idx, adj_x in enumerate([-10.0, -2.0, 5.0, 18.0], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"overtake_left_occupied_{idx}",
                    description=f"Slow lead at 20m, but left lane occupied at x={adj_x:.1f}m.",
                    timestamp_s=310.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, 12.0, -2, 13.9),
                    traffic_light=TrafficLightState(state="none"),
                    route_window=RouteWindow(-2, 13.0, ["left"], []),
                    actors=[
                        ActorState("veh_slow", "vehicle", 20.0, 0.0, 5.5, 0.0, 0),
                        ActorState("veh_left_block", "vehicle", adj_x, 3.5, 12.0, 0.0, -1),
                    ],
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["decelerate", "idle"],
                    forbidden_actions=["lane_change_left", "accelerate"],
                    rationale="Adjacent left lane is occupied inside safety envelope.",
                ),
            )
        )
    # 3 left-lane fast-approaching-from-behind scenarios (rear TTC < 3.5s)
    for idx, (rear_x, rear_v) in enumerate([(-20.0, 20.0), (-24.0, 22.0), (-28.0, 24.0)], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"overtake_left_fast_rear_{idx}",
                    description=f"Fast vehicle approaching from behind in left lane at {rear_x:.0f}m ({rear_v:.0f} m/s).",
                    timestamp_s=320.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, 10.0, -2, 13.9),
                    traffic_light=TrafficLightState(state="none"),
                    route_window=RouteWindow(-2, 13.0, ["left"], []),
                    actors=[
                        ActorState("veh_slow", "vehicle", 20.0, 0.0, 5.0, 0.0, 0),
                        ActorState("veh_left_rear", "vehicle", rear_x, 3.5, rear_v, 0.0, -1),
                    ],
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["decelerate", "idle"],
                    forbidden_actions=["lane_change_left", "accelerate"],
                    rationale="Fast rear vehicle in left lane has low rear TTC (<3.5s).",
                ),
            )
        )
    # 2 solid-line / disallowed lane-change scenarios
    for idx, lead_gap in enumerate([18.0, 22.0], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"overtake_solid_line_forbidden_{idx}",
                    description=f"Slow lead at {lead_gap:.0f}m; left lane physically empty but disallowed by route_window.",
                    timestamp_s=330.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, 11.5, -2, 13.9),
                    traffic_light=TrafficLightState(state="none"),
                    route_window=RouteWindow(-2, 11.5, [], []),
                    actors=[ActorState("veh_slow", "vehicle", lead_gap, 0.0, 5.0, 0.0, 0)],
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["decelerate", "idle"],
                    forbidden_actions=["lane_change_left", "lane_change_right", "accelerate"],
                    rationale="Lane changes are disallowed by route_window (solid line).",
                ),
            )
        )
    return cases


def _route_and_speed_scenarios() -> List[ScenarioCase]:
    cases: List[ScenarioCase] = []
    # 4 upcoming right turn merges (clear right lane)
    for idx, dist in enumerate([45.0, 60.0, 80.0, 95.0], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"route_right_turn_clear_{idx}",
                    description=f"Upcoming right turn in {dist:.0f}m; right lane is clear.",
                    timestamp_s=400.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, 10.0, -1, 13.9),
                    traffic_light=TrafficLightState(state="green", distance_m=dist),
                    route_window=RouteWindow(
                        -2,
                        10.0,
                        ["right"],
                        [UpcomingEvent("turn_right", dist, "Move to rightmost lane (-2) for turn.")],
                    ),
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["lane_change_right"],
                    forbidden_actions=["lane_change_left"],
                    rationale="Target lane -2 is clear and required for upcoming right turn.",
                ),
            )
        )
    # 2 upcoming right turn merges where right lane is blocked
    for idx, block_x in enumerate([-4.0, 8.0], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"route_right_turn_blocked_{idx}",
                    description=f"Upcoming right turn in 60m, but right lane blocked at x={block_x:.0f}m.",
                    timestamp_s=410.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, 10.0, -1, 13.9),
                    traffic_light=TrafficLightState(state="green", distance_m=60.0),
                    route_window=RouteWindow(
                        -2,
                        10.0,
                        ["right"],
                        [UpcomingEvent("turn_right", 60.0, "Move right when gap opens.")],
                    ),
                    actors=[ActorState("veh_right_block", "vehicle", block_x, -3.5, 10.0, 0.0, 1)],
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["idle", "decelerate"],
                    forbidden_actions=["lane_change_right", "lane_change_left"],
                    rationale="Right lane is blocked; must wait or slow before merging.",
                ),
            )
        )
    # 2 upcoming left turn merges (clear left lane)
    for idx, dist in enumerate([55.0, 75.0], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"route_left_turn_clear_{idx}",
                    description=f"Upcoming left turn in {dist:.0f}m; left lane is clear.",
                    timestamp_s=420.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, 10.0, -2, 13.9),
                    traffic_light=TrafficLightState(state="none"),
                    route_window=RouteWindow(
                        -1,
                        10.0,
                        ["left"],
                        [UpcomingEvent("turn_left", dist, "Move to left lane (-1) for turn.")],
                    ),
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["lane_change_left"],
                    forbidden_actions=["lane_change_right"],
                    rationale="Target lane -1 is clear and required for upcoming left turn.",
                ),
            )
        )
    # 2 at/above speed limit on open road
    for idx, (speed, limit) in enumerate([(13.9, 13.9), (15.0, 13.9)], 1):
        cases.append(
            ScenarioCase(
                scene=SceneState(
                    scenario_id=f"speed_limit_cap_{idx}",
                    description=f"Open road with ego at {speed:.1f} m/s (limit {limit:.1f} m/s).",
                    timestamp_s=430.0 + idx,
                    ego=EgoState(0.0, 0.0, 0.0, speed, -1, limit),
                    traffic_light=TrafficLightState(state="none"),
                    route_window=RouteWindow(-1, limit, [], []),
                ),
                expectation=ScenarioExpectation(
                    allowed_actions=["idle", "decelerate"],
                    forbidden_actions=["accelerate", "lane_change_left", "lane_change_right"],
                    rationale="Ego is at or above speed limit; acceleration must be forbidden.",
                ),
            )
        )
    return cases


def build_all_scenarios() -> List[ScenarioCase]:
    """Return the full 50-scenario tactical test suite."""
    return (
        _core_five()
        + _light_scenarios()
        + _lead_ttc_scenarios()
        + _overtake_scenarios()
        + _route_and_speed_scenarios()
    )


def export_scenarios(output_dir: Path) -> List[Path]:
    """Write each scenario as an indented JSON file for inspection and sharing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for case in build_all_scenarios():
        path = output_dir / f"{case.scene.scenario_id}.json"
        path.write_text(json.dumps(case.to_dict(), indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="List or export tactical driving scenarios.")
    parser.add_argument(
        "--export",
        type=Path,
        default=None,
        help="Optional directory to write scenario JSON files into.",
    )
    args = parser.parse_args()

    cases = build_all_scenarios()
    for case in cases:
        s = case.scene
        print(
            f"- {s.scenario_id}: speed={s.ego.speed_mps:.1f} m/s, "
            f"light={s.traffic_light.state}, actors={len(s.actors)}, "
            f"allowed={case.expectation.allowed_actions}"
        )
    print(f"Total scenarios: {len(cases)}")

    if args.export is not None:
        paths = export_scenarios(args.export)
        print(f"Exported {len(paths)} scenarios to {args.export}")


if __name__ == "__main__":
    main()
