import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.generate import build_dataset, examples_for_task, synthetic_tasks, verify_task  # noqa: E402
from tide.protocol import validate_action  # noqa: E402


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = synthetic_tasks(0)
        cls.ds = build_dataset(0)

    def test_task_pool_is_deterministic(self):
        a = [t.to_dict() for t in synthetic_tasks(0)]
        b = [t.to_dict() for t in synthetic_tasks(0)]
        self.assertEqual(a, b)

    def test_every_generated_task_verifies(self):
        for t in self.tasks:
            with self.subTest(t.id):
                self.assertTrue(verify_task(t))

    def test_examples_are_valid_actions(self):
        for ex in self.ds["examples"]:
            with self.subTest(ex["id"]):
                self.assertEqual(validate_action(ex["action"]), [])
                self.assertEqual(ex["state"]["schema"], "tide.state.v0")

    def test_examples_count_equals_plan_steps(self):
        self.assertEqual(sum(len(t.demo_plan) for t in self.tasks), len(self.ds["examples"]))
        t = next(t for t in self.tasks if t.id.startswith("gen.type_note"))
        self.assertEqual(len(examples_for_task(t)), len(t.demo_plan))

    def test_split_disjoint(self):
        by_split = {}
        for t in self.ds["tasks"]:
            by_split.setdefault(t["split"], set()).add(t["id"])
        self.assertTrue(by_split.get("train"))
        self.assertTrue(by_split.get("val"))
        self.assertFalse(by_split["train"] & by_split["val"])

    def test_generator_is_not_tiny(self):
        self.assertGreaterEqual(len(self.tasks), 50)
        self.assertGreaterEqual(len(self.ds["examples"]), 80)


if __name__ == "__main__":
    unittest.main()
