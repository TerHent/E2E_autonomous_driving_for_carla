"""Unit tests for live-mode timeout preset, ablation prompt toggles, and AblationRunner."""

import json
import unittest
import urllib.error
from unittest.mock import patch

from src.ablation_runner import format_markdown_table, run_ablations
from src.scenarios import build_all_scenarios
from src.tactical_planner import (
    MockLLMClient,
    OpenAICompatLLMClient,
    build_tactical_prompt,
)


class TestAblationRunnerAndLivePreset(unittest.TestCase):
    def test_live_driving_preset_has_tight_timeout_and_zero_retries(self) -> None:
        client = OpenAICompatLLMClient.for_live_driving(api_key="test")
        self.assertEqual(client.timeout_s, 2.0)
        self.assertEqual(client.max_retries, 0)

        err_429 = urllib.error.HTTPError(
            url="http://example.test", code=429, msg="Too Many Requests", hdrs=None, fp=None
        )
        with patch("urllib.request.urlopen", side_effect=err_429) as mock_open:
            with self.assertRaises(urllib.error.HTTPError):
                client.complete("sys", "usr")
        self.assertEqual(mock_open.call_count, 1)

    def test_prompt_toggles_omit_tools_and_skills_for_raw_ablation(self) -> None:
        scene = build_all_scenarios()[0].scene
        raw_prompt = json.loads(
            build_tactical_prompt(scene, include_tools=False, include_skills=False)
        )
        self.assertNotIn("tools", raw_prompt)
        self.assertNotIn("active_skills", raw_prompt)
        self.assertIn("traffic_light_raw", raw_prompt)

    def test_run_ablations_produces_all_four_configs_and_markdown(self) -> None:
        results = run_ablations(MockLLMClient(), model_name="mock")
        self.assertEqual(
            [r.config for r in results],
            ["raw_llm", "plus_tools", "plus_skills", "plus_memory"],
        )
        by_cfg = {r.config: r for r in results}
        # Raw baseline (without tools) triggers safety vetoes and has lower raw pass rate.
        self.assertLess(by_cfg["raw_llm"].raw_pass, by_cfg["plus_tools"].raw_pass)
        self.assertGreater(by_cfg["raw_llm"].veto_count, 0)
        # Grounded configs pass all 50 scenarios cleanly.
        self.assertEqual(by_cfg["plus_memory"].verified_pass, 50)

        md = format_markdown_table(results)
        self.assertIn("| `raw_llm` |", md)
        self.assertIn("| `plus_memory` |", md)


if __name__ == "__main__":
    unittest.main()
