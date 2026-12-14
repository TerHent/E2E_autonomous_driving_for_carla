"""LLM tactical decision maker, context builder, and DecisionLog writer."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

from src.memory_manager import ExperienceMemory, is_notable_scene
from src.safety_verifier import VALID_ACTIONS, verify_decision
from src.scenarios import build_all_scenarios
from src.schemas import SceneState
from src.skill_library import select_skills
from src.tactical_tools import summarize_scene_tools

DEFAULT_BASE_URL = "http://atknoll32.air.cit.tum.de:3000/inference"
DEFAULT_MODEL = "Qwen/Qwen3.8-Flash-Next"

SYSTEM_PROMPT = (
    "You are the tactical driving planner for an autonomous vehicle. "
    "Choose exactly one meta-action from: "
    "accelerate, idle, decelerate, lane_change_left, lane_change_right.\n"
    "Always prioritize safety (red lights, low TTC, blocked adjacent lanes) "
    "and follow the long-term route_window when safe.\n"
    'Respond with strict JSON only: {"action": "<meta_action>", "rationale": "<1 short sentence>"}.'
)


class LLMClient(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        ...


@dataclass(frozen=True)
class DecisionLogEntry:
    scenario_id: str
    timestamp_s: float
    model: str
    proposed_action: str
    llm_rationale: str
    safety_allowed: bool
    final_action: str
    safety_reason: str
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OpenAICompatLLMClient:
    """Minimal OpenAI-compatible chat completions client using stdlib urllib."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 512,
        timeout_s: float = 20.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    @classmethod
    def for_live_driving(
        cls,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = "google/gemma-4-31B-it",
        timeout_s: float = 2.0,
        max_tokens: int = 256,
    ) -> OpenAICompatLLMClient:
        """Non-blocking preset for Ylan's 20 Hz closed-loop runner (no retry stalls)."""
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            max_retries=0,
        )

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        body_bytes = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                self.endpoint,
                data=body_bytes,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                msg = body["choices"][0]["message"]
                return (msg.get("content") or "").strip()
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 502, 503, 504) or attempt >= self.max_retries:
                    raise
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(1.0 * (2 ** attempt), 8.0)
                time.sleep(wait_s)
        raise RuntimeError("Unreachable retry loop exit")


class MockLLMClient:
    """Offline deterministic stub for unit tests and --mock dry-runs."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        data = json.loads(user_prompt)
        tools = data.get("tools")
        rw = data["route_window"]
        ego = data["ego"]

        if tools is None:
            # Raw-prompt fallback (no precomputed TTC/lane tools): mimics weaker raw-LLM baseline.
            action = "idle" if ego["speed_mps"] >= ego["speed_limit_mps"] else "accelerate"
            return json.dumps({"action": action, "rationale": "Raw baseline without tactical tools."})

        ttc = tools["ttc_ego_lane"]["ttc_s"]
        gap = tools["ttc_ego_lane"]["gap_m"]

        if tools["traffic_light"]["must_stop"] or (ttc is not None and ttc < 2.5) or (gap is not None and gap < 15.0):
            action, rationale = "decelerate", "Stopping for traffic light or close hazard."
        elif rw["target_lane_id"] != ego["lane_id"]:
            if rw["target_lane_id"] < ego["lane_id"] and tools["right_lane"]["is_free"]:
                action, rationale = "lane_change_right", "Moving to target right lane."
            elif rw["target_lane_id"] > ego["lane_id"] and tools["left_lane"]["is_free"]:
                action, rationale = "lane_change_left", "Moving to target left lane."
            else:
                action, rationale = "idle", "Waiting for safe gap to reach target lane."
        elif gap is not None and gap < 25.0:
            if tools["left_lane"]["is_free"]:
                action, rationale = "lane_change_left", "Overtaking slower lead vehicle."
            else:
                action, rationale = "decelerate", "Slowing behind lead vehicle."
        elif ego["speed_mps"] < ego["speed_limit_mps"]:
            action, rationale = "accelerate", "Road ahead is clear below speed limit."
        else:
            action, rationale = "idle", "Cruising at target speed."

        return json.dumps({"action": action, "rationale": rationale})


def build_tactical_prompt(
    scene: SceneState,
    memory: Optional[ExperienceMemory] = None,
    memory_k: int = 2,
    memory_min_score: float = 0.50,
    include_tools: bool = True,
    include_skills: bool = True,
) -> str:
    """Build compact JSON context combining SceneState, RouteWindow, tools, skills, and memory."""
    closest_actors = sorted(scene.actors, key=lambda a: abs(a.x_m))[:6]
    tools = summarize_scene_tools(scene)
    payload: Dict[str, Any] = {
        "scenario_id": scene.scenario_id,
        "ego": asdict(scene.ego),
        "traffic_light_raw": asdict(scene.traffic_light),
        "route_window": {
            "target_lane_id": scene.route_window.target_lane_id,
            "recommended_speed_mps": scene.route_window.recommended_speed_mps,
            "allowed_lane_changes": scene.route_window.allowed_lane_changes,
            "upcoming_events": [asdict(ev) for ev in scene.route_window.upcoming_events],
        },
        "nearby_actors": [asdict(a) for a in closest_actors],
    }
    if include_tools:
        payload["tools"] = tools
    if include_skills:
        payload["active_skills"] = select_skills(scene, tools)
    if memory is not None:
        payload["working_memory"] = memory.get_working_memory()
        payload["recalled_experiences"] = memory.retrieve(
            scene,
            k=memory_k,
            tools_summary=tools,
            exclude_scenario_id=scene.scenario_id,
            min_score=memory_min_score,
        )
    return json.dumps(payload, indent=2)


def extract_decision_json(raw_text: str) -> tuple[str, str]:
    """Parse LLM output into (action, rationale), falling back safely on bad output."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    candidate = match.group(0) if match else text
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return "decelerate", f"Fallback: unparseable LLM output ({raw_text[:80]!r})."

    action = str(parsed.get("action", "")).strip()
    rationale = str(parsed.get("rationale", "")).strip() or "No rationale provided."
    if action not in VALID_ACTIONS:
        return "decelerate", f"Fallback: invalid action {action!r} from LLM."
    return action, rationale


class TacticalPlanner:
    """Coordinates Context Builder -> LLM -> SafetyVerifier -> DecisionLog."""

    def __init__(
        self,
        llm_client: LLMClient,
        model_name: str = DEFAULT_MODEL,
        log_path: Optional[Path] = None,
        memory: Optional[ExperienceMemory] = None,
        memory_k: int = 2,
        memory_min_score: float = 0.50,
        record_to_memory: bool = False,
        include_tools: bool = True,
        include_skills: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.model_name = model_name
        self.log_path = log_path
        self.memory = memory
        self.memory_k = memory_k
        self.memory_min_score = memory_min_score
        self.record_to_memory = record_to_memory
        self.include_tools = include_tools
        self.include_skills = include_skills

    def decide(self, scene: SceneState) -> DecisionLogEntry:
        user_prompt = build_tactical_prompt(
            scene,
            memory=self.memory,
            memory_k=self.memory_k,
            memory_min_score=self.memory_min_score,
            include_tools=self.include_tools,
            include_skills=self.include_skills,
        )
        t0 = time.perf_counter()
        try:
            raw = self.llm_client.complete(SYSTEM_PROMPT, user_prompt)
            proposed_action, rationale = extract_decision_json(raw)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError) as exc:
            proposed_action = "decelerate"
            rationale = f"Fallback: LLM request failed ({exc})."
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        verdict = verify_decision(scene, proposed_action)
        if self.memory is not None:
            self.memory.update_intention(verdict.final_action, scene)
            if (
                self.record_to_memory
                and verdict.allowed
                and is_notable_scene(scene, safety_allowed=True)
            ):
                self.memory.add_experience(scene, verdict.final_action, rationale)
        entry = DecisionLogEntry(
            scenario_id=scene.scenario_id,
            timestamp_s=scene.timestamp_s,
            model=self.model_name,
            proposed_action=proposed_action,
            llm_rationale=rationale,
            safety_allowed=verdict.allowed,
            final_action=verdict.final_action,
            safety_reason=verdict.reason,
            latency_ms=latency_ms,
        )
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry.to_dict()) + "\n")
        return entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TacticalPlanner on scenarios or recordings.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name on inference server.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL.")
    parser.add_argument("--mock", action="store_true", help="Use offline MockLLMClient.")
    parser.add_argument("--benchmark", action="store_true", help="Run all 5 built-in scenarios.")
    parser.add_argument("--jsonl", type=Path, default=None, help="Recorded SceneState .jsonl path.")
    parser.add_argument("--frame", type=int, default=0, help="0-based frame index in --jsonl.")
    parser.add_argument("--log-out", type=Path, default=None, help="Optional DecisionLog .jsonl path.")
    parser.add_argument(
        "--delay-ms",
        type=int,
        default=250,
        help="Delay between benchmark calls in ms to avoid 429 rate limits (default: 250).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use tight live-driving timeout (2.0s, max_retries=0) instead of retry backoff.",
    )
    args = parser.parse_args()

    if args.mock:
        client: LLMClient = MockLLMClient()
        model_label = "mock"
    else:
        api_key = os.environ.get("CHAIR_LLM_API_KEY", "").strip()
        if not api_key:
            print("Error: set CHAIR_LLM_API_KEY or pass --mock.", file=sys.stderr)
            return 1
        if args.live:
            client = OpenAICompatLLMClient.for_live_driving(
                api_key=api_key,
                base_url=args.base_url,
                model=args.model,
            )
        else:
            client = OpenAICompatLLMClient(
                api_key=api_key,
                base_url=args.base_url,
                model=args.model,
            )
        model_label = args.model

    planner = TacticalPlanner(client, model_name=model_label, log_path=args.log_out)

    if args.jsonl is not None:
        lines = args.jsonl.read_text(encoding="utf-8").splitlines()
        scene = SceneState.from_dict(json.loads(lines[args.frame]))
        print(json.dumps(planner.decide(scene).to_dict(), indent=2))
        return 0

    if args.benchmark:
        passed = 0
        cases = build_all_scenarios()
        delay_s = 0.0 if args.mock else max(0.0, args.delay_ms / 1000.0)
        for idx, case in enumerate(cases):
            if idx > 0 and delay_s > 0.0:
                time.sleep(delay_s)
            entry = planner.decide(case.scene)
            ok = entry.final_action in case.expectation.allowed_actions
            passed += int(ok)
            status = "PASS" if ok else "FAIL"
            print(
                f"[{status}] {entry.scenario_id}: proposed={entry.proposed_action} "
                f"final={entry.final_action} allowed={entry.safety_allowed} "
                f"({entry.latency_ms} ms) | {entry.llm_rationale}"
            )
        print(f"Summary: {passed}/{len(cases)} scenarios matched expected actions.")
        return 0 if passed == len(cases) else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
