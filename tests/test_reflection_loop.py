"""Unit tests for the post-episode Reflection Loop and veto-to-memory learning."""

import json
import tempfile
import unittest
from pathlib import Path

from src.memory_manager import ExperienceMemory
from src.reflection_loop import reflect_on_decision_log
from src.scenarios import build_all_scenarios
from src.tactical_planner import TacticalPlanner, build_tactical_prompt


class _RecklessLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return '{"action": "accelerate", "rationale": "Try to speed through."}'


class _ReflectorLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return "Never accelerate when approaching a red light; brake early."


class TestReflectionLoop(unittest.TestCase):
    def setUp(self) -> None:
        self.by_id = {c.scene.scenario_id: c.scene for c in build_all_scenarios()}

    def test_vetoed_decision_becomes_recalled_lesson_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "decisions.jsonl"
            mem_path = Path(tmpdir) / "experiences.jsonl"

            # 1. Reckless LLM proposes "accelerate" on red_light_stop -> vetoed & logged
            planner = TacticalPlanner(_RecklessLLM(), model_name="reckless", log_path=log_path)
            entry1 = planner.decide(self.by_id["red_light_stop"])
            entry2 = planner.decide(self.by_id["red_light_stop"])  # duplicate veto
            self.assertFalse(entry1.safety_allowed)
            self.assertFalse(entry2.safety_allowed)

            # 2. Reflection diagnoses the veto and writes 1 deduplicated lesson
            memory = ExperienceMemory(store_path=mem_path)
            report = reflect_on_decision_log(log_path, memory)
            self.assertEqual(report.total_decisions, 2)
            self.assertEqual(report.vetoed_count, 2)
            self.assertEqual(report.lessons_added, 1)
            self.assertEqual(report.duplicates_skipped, 1)
            self.assertEqual(len(memory.entries), 1)
            self.assertIn("Avoid 'accelerate'", memory.entries[0].lesson or "")

            # 3. On a similar red-light scenario, the lesson is recalled in the prompt
            prompt = json.loads(
                build_tactical_prompt(
                    self.by_id["light_red_stop_3"], memory=memory, memory_k=1
                )
            )
            self.assertEqual(len(prompt["recalled_experiences"]), 1)
            self.assertIn("lesson", prompt["recalled_experiences"][0])

    def test_llm_assisted_reflection_uses_custom_lesson(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "decisions.jsonl"
            planner = TacticalPlanner(_RecklessLLM(), model_name="reckless", log_path=log_path)
            planner.decide(self.by_id["red_light_stop"])

            memory = ExperienceMemory()
            report = reflect_on_decision_log(log_path, memory, llm_client=_ReflectorLLM())
            self.assertEqual(report.lessons_added, 1)
            self.assertEqual(
                memory.entries[0].lesson,
                "Never accelerate when approaching a red light; brake early.",
            )


if __name__ == "__main__":
    unittest.main()
