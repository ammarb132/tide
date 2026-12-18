import hashlib
import json
import pathlib
import re
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.executor import run_plan_on_ledger  # noqa: E402
from tide.generate_dag import generate_tasks  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.protocol import validate_plan_dict  # noqa: E402
from tide.schedule import plan_from_dict  # noqa: E402
from tide.tasks import goal_ok  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402

DATA = ROOT / "data" / "d1_dag"
BENCH = ROOT / "bench" / "parallel" / "tasks.json"


def _jsonl(name):
    return [json.loads(x) for x in (DATA / name).read_text().splitlines() if x.strip()]


def _quoted(text):
    return set(re.findall(r'"([^"]+)"', text)) | set(re.findall(r"'([^']+)'", text))


class GenerateDagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = _jsonl("tasks.jsonl")
        cls.examples = _jsonl("examples.jsonl")
        cls.sft = _jsonl("sft_messages.jsonl")
        cls.meta = json.loads((DATA / "meta.json").read_text())
        cls.bench = json.loads(BENCH.read_text())["tasks"]

    def test_files_and_counts(self):
        self.assertGreaterEqual(self.meta["n_tasks"], 150)
        self.assertEqual(len(self.tasks), self.meta["n_tasks"])
        self.assertEqual(len(self.examples), self.meta["n_tasks"])
        self.assertEqual(len(self.sft), self.meta["n_tasks"])
        self.assertTrue((DATA / "CARD.md").exists())
        self.assertTrue((DATA / "sft_messages.jsonl").stat().st_size > 1000)

    def test_split_disjoint_and_80_20(self):
        tr = {t["id"] for t in self.tasks if t["split"] == "train"}
        va = {t["id"] for t in self.tasks if t["split"] == "val"}
        self.assertFalse(tr & va)
        self.assertEqual(len(tr) + len(va), len(self.tasks))
        self.assertEqual({t["split"] for t in self.tasks}, {"train", "val"})
        self.assertEqual(len(va), round(0.2 * len(self.tasks)))
        self.assertEqual(self.meta["split_counts"], {"val": len(va), "train": len(tr)})
        for e in self.examples:
            self.assertEqual(e["split"], next(t["split"] for t in self.tasks
                                              if t["id"] == e["task_id"]))

    def test_zero_instruction_and_payload_overlap_with_benchmark(self):
        bench_ins = {t["instruction"] for t in self.bench}
        gen_ins = {t["instruction"] for t in self.tasks}
        self.assertFalse(bench_ins & gen_ins)
        bench_lits = set()
        for t in self.bench:
            bench_lits |= _quoted(t["instruction"])
        gen_lits = set()
        for t in self.tasks:
            gen_lits |= _quoted(t["instruction"])
        self.assertFalse(bench_lits & gen_lits, bench_lits & gen_lits)

    def test_every_task_verifies_on_ledger_multiappworld(self):
        for t in self.tasks:
            with self.subTest(task=t["id"]):
                self.assertTrue(t.get("verified"))
                self.assertEqual(validate_plan_dict(t["plan"]), [])
                w = MultiAppWorld(t["start"], latency_scale=0.0)
                rep = run_plan_on_ledger(plan_from_dict(t["plan"]), Ledger(w))
                self.assertTrue(rep.ok, (t["id"], rep.to_dict()))
                self.assertTrue(goal_ok(t["success"], w.goal_view()), t["id"])
                self.assertEqual(t["n_nodes"], len(t["plan"]["nodes"]))
                self.assertGreaterEqual(t["n_nodes"], 2)

    def test_examples_and_sft_targets_are_valid_plans(self):
        for e in self.examples:
            self.assertEqual(validate_plan_dict(e["plan"]), [], e["task_id"])
            self.assertEqual(e["plan"]["schema"], "tide.plan.v0")
            self.assertIn("state", e)
            self.assertTrue(e["verified"])
            for k in ("id", "task_id", "split", "instruction", "state", "rev",
                      "plan", "n_nodes", "max_parallel_width", "verified"):
                self.assertIn(k, e)
        for s in self.sft:
            self.assertEqual([m["role"] for m in s["messages"]],
                             ["system", "user", "assistant"])
            target = json.loads(s["messages"][-1]["content"])
            self.assertEqual(validate_plan_dict(target), [], s["id"])
            self.assertIn("tide.plan.v0", s["messages"][0]["content"])
            self.assertEqual(s["messages"][1]["content"].split("\n\nSTATE:")[0],
                             next(t["instruction"] for t in self.tasks
                                  if t["id"] == "d1dag." + s["id"].split(".")[1]))

    def test_meta_stats(self):
        m = self.meta
        ops = {}
        labels = set()
        for t in self.tasks:
            labels |= set(t["labels"])
            for n in t["plan"]["nodes"]:
                ops[n["action"]["op"]] = ops.get(n["action"]["op"], 0) + 1
        self.assertEqual(ops, m["op_histogram"])
        self.assertGreater(m["mean_nodes"], 2)
        self.assertGreater(m["mean_dag_width"], 1.0)
        self.assertIn("refuse_destructive", m["family_counts"])
        self.assertEqual(m["labels_missing_from_train"], [])

    def test_generator_is_deterministic(self):
        a = generate_tasks(seed=0, target=20)
        b = generate_tasks(seed=0, target=20)
        self.assertEqual(len(a), len(b))
        self.assertEqual([t["instruction"] for t in a], [t["instruction"] for t in b])
        self.assertEqual([t["plan"] for t in a], [t["plan"] for t in b])
        # saved dataset is exactly the deterministic seed-0 generation
        self.assertEqual([t["instruction"] for t in a],
                         [t["instruction"] for t in self.tasks[:20]])
        self.assertEqual([t["plan"] for t in a], [t["plan"] for t in self.tasks[:20]])


if __name__ == "__main__":
    unittest.main()
