"""Unit tests for the hybrid Experience & Memory Manager."""

import json
import tempfile
import unittest
from pathlib import Path

from src.memory_manager import DrivingContextState, ExperienceMemory, is_notable_scene
from src.scenarios import build_all_scenarios
from src.tactical_planner import MockLLMClient, TacticalPlanner, build_tactical_prompt


class TestMemoryManager(unittest.TestCase):
    def setUp(self) -> None:
        self.by_id = {c.scene.scenario_id: c.scene for c in build_all_scenarios()}

    def test_retrieves_semantically_and_kinematically_closest_experience(self) -> None:
        mem = ExperienceMemory()
        mem.add_experience(
            self.by_id["red_light_stop"],
            "decelerate",
            "Red light ahead; stop safely.",
        )
        mem.add_experience(
            self.by_id["slow_lead_overtake_left_free"],
            "lane_change_left",
            "Left lane clear for overtake.",
        )
        mem.add_experience(
            self.by_id["emergency_pedestrian_crossing"],
            "decelerate",
            "Pedestrian crossing at low TTC.",
            lesson="Always brake immediately for pedestrians in crosswalk.",
        )

        # Query with another red-light + close pedestrian scenario
        recalled = mem.retrieve(self.by_id["light_red_pedestrian_close"], k=2)
        self.assertEqual(len(recalled), 2)
        recalled_ids = {r["scenario_id"] for r in recalled}
        self.assertIn("emergency_pedestrian_crossing", recalled_ids)
        self.assertIn("red_light_stop", recalled_ids)

        # Query with another clear left-lane overtake
        recalled_ot = mem.retrieve(self.by_id["overtake_left_clear_1"], k=1)
        self.assertEqual(recalled_ot[0]["scenario_id"], "slow_lead_overtake_left_free")

    def test_persists_and_reloads_jsonl_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "experiences.jsonl"
            mem1 = ExperienceMemory(store_path=store)
            mem1.add_experience(
                self.by_id["upcoming_right_turn_merge"],
                "lane_change_right",
                "Move to target lane -2.",
                lesson="Merge early when gap is open.",
            )

            mem2 = ExperienceMemory(store_path=store)
            self.assertEqual(len(mem2.entries), 1)
            self.assertEqual(mem2.entries[0].action, "lane_change_right")
            self.assertEqual(mem2.entries[0].lesson, "Merge early when gap is open.")

    def test_planner_injects_working_memory_and_recalled_experiences(self) -> None:
        mem = ExperienceMemory(
            state=DrivingContextState(
                driving_style="cautious",
                user_preferences={"avoid_sudden_braking": True},
            )
        )
        mem.add_experience(
            self.by_id["slow_lead_overtake_left_free"],
            "lane_change_left",
            "Left lane clear.",
        )

        prompt = json.loads(
            build_tactical_prompt(self.by_id["overtake_left_clear_1"], memory=mem, memory_k=1)
        )
        self.assertEqual(prompt["working_memory"]["driving_style"], "cautious")
        self.assertEqual(len(prompt["recalled_experiences"]), 1)
        self.assertEqual(
            prompt["recalled_experiences"][0]["scenario_id"],
            "slow_lead_overtake_left_free",
        )

        planner = TacticalPlanner(MockLLMClient(), model_name="mock", memory=mem, record_to_memory=True)
        entry = planner.decide(self.by_id["overtake_left_clear_1"])
        self.assertEqual(entry.final_action, "lane_change_left")
        self.assertEqual(mem.state.active_intention, "executing_lane_change_left")
        # Near-duplicate overtake is deduplicated; distinct merge is recorded.
        self.assertEqual(len(mem.entries), 1)
        planner.decide(self.by_id["upcoming_right_turn_merge"])
        self.assertEqual(len(mem.entries), 2)

    def test_deduplication_and_min_score_prevent_memory_bloat_and_bias(self) -> None:
        mem = ExperienceMemory()
        first = mem.add_experience(
            self.by_id["red_light_stop"], "decelerate", "Red light stop."
        )
        dup = mem.add_experience(
            self.by_id["red_light_stop"], "decelerate", "Red light stop again."
        )
        self.assertIsNotNone(first)
        self.assertIsNone(dup)
        self.assertEqual(len(mem.entries), 1)

        # Unrelated clear right-turn merge should NOT recall red_light_stop at min_score=0.50
        prompt = json.loads(
            build_tactical_prompt(
                self.by_id["upcoming_right_turn_merge"],
                memory=mem,
                memory_k=2,
                memory_min_score=0.50,
            )
        )
        self.assertEqual(prompt["recalled_experiences"], [])

    def test_is_notable_scene_skips_routine_cruising(self) -> None:
        self.assertTrue(is_notable_scene(self.by_id["red_light_stop"]))
        self.assertTrue(is_notable_scene(self.by_id["emergency_pedestrian_crossing"]))
        self.assertFalse(is_notable_scene(self.by_id["lead_safe_follow_4"]))


if __name__ == "__main__":
    unittest.main()
