"""Unit tests for TacticalPlanner, prompt builder, JSON parsing, and DecisionLog."""

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from src.scenarios import build_all_scenarios
from src.tactical_planner import (
    MockLLMClient,
    OpenAICompatLLMClient,
    TacticalPlanner,
    build_tactical_prompt,
    extract_decision_json,
)


class _StubLLM:
    def __init__(self, response: str) -> None:
        self.response = response

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return self.response


class _FailingLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise TimeoutError("simulated timeout")


class TestTacticalPlanner(unittest.TestCase):
    def test_build_tactical_prompt_contains_tools_and_route(self) -> None:
        scene = build_all_scenarios()[0].scene
        prompt = build_tactical_prompt(scene)
        parsed = json.loads(prompt)
        self.assertEqual(parsed["scenario_id"], "red_light_stop")
        self.assertIn("tools", parsed)
        self.assertIn("route_window", parsed)
        self.assertTrue(parsed["tools"]["traffic_light"]["must_stop"])

    def test_extract_decision_json_handles_fences_and_bad_output(self) -> None:
        action, rationale = extract_decision_json(
            '```json\n{"action": "decelerate", "rationale": "Red light."}\n```'
        )
        self.assertEqual(action, "decelerate")
        self.assertEqual(rationale, "Red light.")

        bad_action, bad_rationale = extract_decision_json("not json at all")
        self.assertEqual(bad_action, "decelerate")
        self.assertIn("Fallback", bad_rationale)

    def test_unsafe_llm_proposal_is_vetoed_and_logged(self) -> None:
        scene = build_all_scenarios()[0].scene  # red_light_stop
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "decisions.jsonl"
            planner = TacticalPlanner(
                _StubLLM('{"action": "accelerate", "rationale": "Go fast."}'),
                model_name="stub",
                log_path=log_path,
            )
            entry = planner.decide(scene)
            self.assertEqual(entry.proposed_action, "accelerate")
            self.assertFalse(entry.safety_allowed)
            self.assertEqual(entry.final_action, "decelerate")

            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            logged = json.loads(lines[0])
            self.assertEqual(logged["final_action"], "decelerate")

    def test_network_error_falls_back_safely(self) -> None:
        scene = build_all_scenarios()[4].scene  # emergency_pedestrian_crossing
        planner = TacticalPlanner(_FailingLLM(), model_name="failing")
        entry = planner.decide(scene)
        self.assertEqual(entry.proposed_action, "decelerate")
        self.assertTrue(entry.safety_allowed)
        self.assertEqual(entry.final_action, "decelerate")

    def test_mock_planner_passes_all_five_scenarios(self) -> None:
        planner = TacticalPlanner(MockLLMClient(), model_name="mock")
        for case in build_all_scenarios():
            entry = planner.decide(case.scene)
            self.assertIn(
                entry.final_action,
                case.expectation.allowed_actions,
                f"Failed {case.scene.scenario_id}: {entry}",
            )

    def test_http_429_retries_and_succeeds(self) -> None:
        class _FakeResp:
            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps(
                    {"choices": [{"message": {"content": '{"action":"idle","rationale":"ok"}'}}]}
                ).encode("utf-8")

        err_429 = urllib.error.HTTPError(
            url="http://example.test", code=429, msg="Too Many Requests", hdrs=None, fp=None
        )
        client = OpenAICompatLLMClient(api_key="test", max_retries=2)
        with patch("urllib.request.urlopen", side_effect=[err_429, _FakeResp()]) as mock_open, patch(
            "time.sleep"
        ) as mock_sleep:
            out = client.complete("sys", "usr")
        self.assertIn("idle", out)
        self.assertEqual(mock_open.call_count, 2)
        mock_sleep.assert_called_once()


if __name__ == "__main__":
    unittest.main()
