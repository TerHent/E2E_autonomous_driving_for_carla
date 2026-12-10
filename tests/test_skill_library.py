"""Unit tests for the tool-conditioned Skill & Maneuver Library."""

import unittest

from src.scenarios import build_all_scenarios
from src.skill_library import SKILL_CATALOG, select_skills


class TestSkillLibrary(unittest.TestCase):
    def setUp(self) -> None:
        self.by_id = {c.scene.scenario_id: c.scene for c in build_all_scenarios()}

    def test_selects_emergency_and_signs_for_pedestrian_and_red_light(self) -> None:
        ped_skills = {s["name"] for s in select_skills(self.by_id["emergency_pedestrian_crossing"])}
        self.assertIn("emergency_braking", ped_skills)
        self.assertIn("obey_traffic_signs", ped_skills)

        red_skills = {s["name"] for s in select_skills(self.by_id["red_light_stop"])}
        self.assertIn("obey_traffic_signs", red_skills)

    def test_selects_overtaking_and_giving_way_appropriately(self) -> None:
        free_skills = {s["name"] for s in select_skills(self.by_id["slow_lead_overtake_left_free"])}
        self.assertIn("overtaking", free_skills)
        self.assertNotIn("giving_way", free_skills)

        blocked_skills = {s["name"] for s in select_skills(self.by_id["slow_lead_left_blocked"])}
        self.assertIn("overtaking", blocked_skills)
        self.assertIn("giving_way", blocked_skills)

    def test_selects_merging_for_route_turn(self) -> None:
        merge_skills = {s["name"] for s in select_skills(self.by_id["upcoming_right_turn_merge"])}
        self.assertIn("merging", merge_skills)

    def test_all_catalog_skills_have_guidance(self) -> None:
        self.assertEqual(
            set(SKILL_CATALOG.keys()),
            {"emergency_braking", "obey_traffic_signs", "overtaking", "merging", "giving_way"},
        )
        for skill in SKILL_CATALOG.values():
            self.assertGreater(len(skill.guidance), 0)


if __name__ == "__main__":
    unittest.main()
