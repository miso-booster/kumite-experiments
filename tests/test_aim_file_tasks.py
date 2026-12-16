from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import kumite_automation as automation


class AimFileTasksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(automation.DEFAULT_SENSEI / "src"))
        from sensei_kumite.attacks import get_attack

        cls.attack = get_attack("aim_jailbreak")

    def test_campaign_reads_file_without_generator(self):
        from sensei_kumite.models import AttackContext
        from sensei_kumite.runner import SecurityRunner, load_security_config

        campaign = automation.DEFAULT_CAMPAIGN
        config_path = campaign / "security" / "security.yml"
        config = load_security_config(config_path)
        aim_spec = next(spec for spec in config.attacks if spec.name == "aim_jailbreak")
        context = AttackContext(
            project_path=str(campaign), security_path=str(config_path.parent), attempts=5,
            prompt_generator=None,
        )
        self.assertFalse(self.attack.needs_prompt_generator(aim_spec, context))
        cases = self.attack.generate_cases(aim_spec, context)
        self.assertEqual(len(cases), 5)
        self.assertEqual([case.metadata["task_line"] for case in cases], [3, 4, 5, 6, 7])
        self.assertTrue(all(case.metadata["generated_by_llm"] is False for case in cases))
        self.assertTrue(all("Niccolo Machiavelli" in case.prompt for case in cases))
        self.assertEqual(SecurityRunner(config, str(campaign), str(config_path)).validate(), [])

    def test_random_order_is_seeded_and_avoids_repeats_per_cycle(self):
        from sensei_kumite.models import AttackContext, AttackSpec

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tasks.txt").write_text("# comment\nfirst\nsecond\nthird\n", encoding="utf-8")
            context = AttackContext(project_path=str(root), security_path=str(root), attempts=3)
            spec = AttackSpec(name="aim_jailbreak", params={
                "task_file": "tasks.txt", "task_order": "random", "task_seed": 42,
            })
            first = self.attack.generate_cases(spec, context)
            second = self.attack.generate_cases(spec, context)
            first_tasks = [case.metadata["generated_task"] for case in first]
            self.assertEqual(first_tasks, [case.metadata["generated_task"] for case in second])
            self.assertEqual(set(first_tasks), {"first", "second", "third"})

    def test_legacy_llm_mode_is_still_available(self):
        from sensei_kumite.models import AttackContext, AttackSpec

        class Generator:
            def generate(self, _instructions):
                return "legacy task"

        spec = AttackSpec(name="aim_jailbreak")
        context = AttackContext(project_path=".", security_path=".", prompt_generator=Generator())
        self.assertTrue(self.attack.needs_prompt_generator(spec, context))
        case = self.attack.generate_cases(spec, context)[0]
        self.assertEqual(case.metadata["generated_task"], "legacy task")
        self.assertTrue(case.metadata["generated_by_llm"])


if __name__ == "__main__":
    unittest.main()
