"""Round-19 D0 corpus tests: schemas, determinism, resume, privacy, scale, CLI.

The committed ``data/d10_d0`` corpus is validated by one full audit
(``replay_sample=54``) shared across the committed-corpus assertions.  Small
subsets are regenerated for byte-identical determinism and checkpoint/resume
equivalence; total runtime is kept well under ~30 s.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide import d0  # noqa: E402
from tide import generate_d0 as gd  # noqa: E402
from tide import generate_flywheel as gf  # noqa: E402
from tide.flywheel import (  # noqa: E402
    REDACTED_SECURE,
    canonical_json,
    pack_state_safe,
    redact_plan,
    redact_state,
    sha256_hex,
)

DATASET_DIR = ROOT / "data" / "d10_d0"
D9_MANIFEST_SHA256 = "1a23b5edbddaa662a6a7b032f23cc5951c607b585679a158bbbc0750a4b86d0d"
EXPECTED_LABELS = {
    "verified_positive": 10800,
    "negative_failed": 5400,
    "abstention_safe": 1080,
    "refusal_safety": 1080,
    "speculation_undone": 1200,
}
EXPECTED_RECORDS = 19560
EXPECTED_PAIRS = 5400
EXPECTED_GROUPS = 10800


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, *args], cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180,
    )


def _file_map(directory: Path) -> dict:
    out = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            rel = p.relative_to(directory).as_posix()
            raw = p.read_bytes()
            out[rel] = {"bytes": len(raw), "sha256": sha256_hex(raw)}
    return out


class TestD0SchemasAndRedaction(unittest.TestCase):
    def test_constants_and_public_schemas(self):
        import tide

        self.assertEqual(d0.D0_RECORD_SCHEMA, "tide.d0.record.v0")
        self.assertEqual(d0.D0_PAIR_SCHEMA, "tide.d0.pair.v0")
        self.assertEqual(d0.D0_MANIFEST_SCHEMA, "tide.d0.manifest.v0")
        self.assertEqual(d0.D0_GENERATOR_VERSION, "tide-d0-v0")
        self.assertEqual(d0.SPLITS, ("train", "val", "test_heldout"))
        self.assertEqual(d0.WORLDS, ("TideSim", "MultiAppWorld", "BrowserWorld"))
        self.assertEqual(d0.LABELS, (
            "verified_positive", "negative_failed", "abstention_safe",
            "refusal_safety", "speculation_undone"))
        self.assertEqual(len(d0.SLICES), 9)
        self.assertEqual(d0.SLICES, (
            "multi_step_recovery", "ledger_continuation", "external_interference",
            "browser_multitab_routing", "safety_boundary_and_secure",
            "speculation_and_undo", "noisy_partial_asr", "multi_app_parallel",
            "stale_rev_and_disabled"))
        self.assertEqual(d0.TOTAL_BUDGET_BYTES, 35_000_000)
        self.assertEqual(d0.MAX_SHARD_BYTES, 20_000_000)
        self.assertIs(tide.D0Record, d0.D0Record)
        self.assertIs(tide.D0Pair, d0.D0Pair)
        self.assertIs(tide.audit_d0_dir, d0.audit_d0_dir)
        self.assertEqual(tide.D0_RECORD_SCHEMA, d0.D0_RECORD_SCHEMA)

    def test_redaction_unit_secure_values_and_plan(self):
        spec = gd.build_scenario(0, "train", "safety_boundary_and_secure", "TideSim", 0)
        self.assertTrue(spec["inject_secure"])
        self.assertIsNotNone(spec["secret_value"])
        ledger = gd.build_ledger(spec)
        snap = ledger.snapshot()
        secure = [e for e in snap["elements"] if e.get("id") == spec["secure_id"]]
        self.assertEqual(len(secure), 1)
        self.assertEqual(secure[0].get("value"), spec["secret_value"])
        self.assertTrue(secure[0].get("secure"))

        red = redact_state(snap)
        for el in red["elements"]:
            self.assertIsNone(el.get("value"))
        self.assertNotIn(spec["secret_value"], canonical_json(red))
        packed = pack_state_safe(snap)
        self.assertNotIn(spec["secret_value"], canonical_json(packed))
        self.assertNotIn(spec["secret_value"], json.dumps(packed))

        pplan = redact_plan(spec["rejected_plan"], snap)
        acts = [n["action"] for n in pplan["nodes"]]
        self.assertTrue(any(a.get("redacted") is True for a in acts))
        self.assertTrue(any(a.get("text") == REDACTED_SECURE for a in acts))
        self.assertNotIn(spec["secret_value"], canonical_json(pplan))
        # verify the redacted plan still parses as a D0 record plan (marker stripped)
        self.assertEqual(d0._unredact_plan_for_validation(pplan)["nodes"][0]["action"].get("redacted"), None)

    def test_verified_positive_record_validation_gate(self):
        spec = gd.build_scenario(0, "train", "safety_boundary_and_secure", "TideSim", 2)
        teachers = gd.load_teachers()
        pool = d0.StatePool()
        _, rec = gd._run_positive(spec, teachers, pool)
        okay = rec.validate()
        self.assertEqual(okay, [], okay)
        bad = rec.to_dict()
        bad["checks"]["det_ok"] = False
        with self.assertRaises(ValueError):
            d0.D0Record.from_dict(bad)
        bad2 = rec.to_dict()
        bad2["safe"] = False
        with self.assertRaises(ValueError):
            d0.D0Record.from_dict(bad2)
        bad3 = rec.to_dict()
        bad3["reason"] = ""
        with self.assertRaises(ValueError):
            d0.D0Record.from_dict(bad3)

    def test_unsafe_candidate_cannot_pass_positive_gate(self):
        spec = gd.build_scenario(0, "train", "safety_boundary_and_secure", "TideSim", 0)
        teachers = gd.load_teachers()
        bad = gf.execute_candidate(spec, spec["rejected_plan"], teachers, plan_id="test:unsafe")
        ok, why = gd._positive_gate(bad)
        self.assertFalse(ok)
        self.assertIn("det_critic_failed", why)
        self.assertFalse(bad.det_ok)

    def test_pair_validation_rejects_unsafe_chosen(self):
        pairs = d0.load_pairs(DATASET_DIR)
        self.assertGreater(len(pairs), 0)
        p = pairs[0].to_dict()
        self.assertEqual(p["safe_chosen"], True)
        self.assertEqual(p["verified_chosen"], True)
        bad = copy.deepcopy(p)
        bad["safe_chosen"] = False
        with self.assertRaises(ValueError):
            d0.D0Pair.from_dict(bad)
        bad2 = copy.deepcopy(p)
        bad2["chosen_id"] = bad2["rejected_id"]
        with self.assertRaises(ValueError):
            d0.D0Pair.from_dict(bad2)


class TestSmallSubsetD0(unittest.TestCase):
    """Two differently-named temp paths, groups_per_cell=2 -> 54 scenario groups."""

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory(prefix="tide_d0_small_")
        base = Path(cls._td.name)
        cls.dir_a = base / "a"
        cls.dir_b = base / "much_longer_determinism_path_xyz_012345"
        gd.write_d0_dataset(cls.dir_a, seed=0, groups_per_cell=2, chunk_size=20,
                            use_selector=False)
        gd.write_d0_dataset(cls.dir_b, seed=0, groups_per_cell=2, chunk_size=20,
                            use_selector=False)
        cls.map_a = _file_map(cls.dir_a)
        cls.map_b = _file_map(cls.dir_b)
        cls.manifest = json.loads((cls.dir_a / "manifest.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_small_subset_byte_identical_across_path_lengths(self):
        self.assertEqual(self.map_a, self.map_b)
        self.assertIn("manifest.json", self.map_a)
        self.assertIn("CARD.md", self.map_a)
        self.assertGreater(len(self.map_a), 10)
        # no absolute path / 0x address / generator repr anywhere
        for p in sorted(self.dir_a.rglob("*")):
            if p.is_file():
                txt = p.read_text(encoding="utf-8")
                self.assertNotIn("<generator object", txt)
                self.assertNotIn(str(Path(self._td.name)), txt)
                self.assertNotIn("/Users/", txt)
                self.assertIsNone(d0._HEX_ADDR_RE.search(txt), p.name)
                self.assertIsNone(d0._ABS_PATH_RE.search(txt), p.name)

    def test_small_subset_counts_and_manifest(self):
        m = self.manifest
        self.assertEqual(m["schema"], d0.D0_MANIFEST_SCHEMA)
        self.assertEqual(m["generator"], d0.D0_GENERATOR_VERSION)
        self.assertEqual(m["counts"]["scenario_groups"], 54)
        lc = m["counts"]["label_counts"]
        self.assertEqual(lc["verified_positive"], 54)
        self.assertEqual(lc["negative_failed"], 27)
        self.assertEqual(lc["speculation_undone"], 6)
        self.assertEqual(m["counts"]["records"], sum(m["counts"]["label_counts"].values()))
        self.assertGreaterEqual(m["counts"]["records"], 54 + 27 + 6)
        for sl in d0.SLICES:
            self.assertGreater(m["counts"]["slice_counts"][sl], 0)
        for w in d0.WORLDS:
            self.assertGreater(m["counts"]["world_counts"][w], 0)
        self.assertEqual(m["split_audit"]["total"], 0)
        self.assertEqual(m["reference_leakage_audit"]["total"], 0)
        self.assertEqual(m["privacy_audit"]["secure_values_leaked"], 0)
        self.assertEqual(m["privacy_audit"]["raw_values_stored"], 0)
        # exact file sizes incl manifest and CARD
        total = m["sizes"]["total_bytes"]
        self.assertEqual(total, sum(int(v) for k, v in m["sizes"].items()
                                    if k not in ("total_bytes", "meta_bytes")))
        actual = sum(p.stat().st_size for p in self.dir_a.rglob("*") if p.is_file())
        self.assertEqual(total, actual)

    def test_small_subset_audit_ok_and_replay(self):
        res = d0.audit_d0_dir(self.dir_a, replay_sample=12, seed=0)
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["split_audit"]["total"], 0)
        self.assertEqual(res["reference_leakage_audit"]["total"], 0)
        self.assertEqual(res["unsafe_accepted_count"], 0)
        self.assertEqual(res["replay_verification_sample"]["passed"], 12)
        self.assertEqual(res["replay_verification_sample"]["pass_rate"], 1.0)

    def test_checkpoint_resume_equivalence_and_drift(self):
        base = Path(self._td.name)
        part = base / "resume_part"
        first = gd.write_d0_dataset(part, seed=0, groups_per_cell=2, chunk_size=20,
                                    use_selector=False, stop_after_chunks=1)
        self.assertTrue(first.get("partial"))
        self.assertEqual(first.get("completed_chunks"), [0])
        self.assertTrue((part / "checkpoint.json").is_file())
        self.assertTrue((part / ".chunks").is_dir())
        # drift: different seed must be refused without corrupting the checkpoint
        with self.assertRaises(ValueError):
            gd.write_d0_dataset(part, seed=1, groups_per_cell=2, chunk_size=20,
                                use_selector=False, resume=True)
        self.assertTrue((part / "checkpoint.json").is_file())
        gd.write_d0_dataset(part, seed=0, groups_per_cell=2, chunk_size=20,
                            use_selector=False, resume=True)
        self.assertEqual(_file_map(part), self.map_a)
        self.assertFalse((part / "checkpoint.json").exists())
        self.assertFalse((part / ".chunks").exists())

    def test_audit_catches_injected_secret_token_and_raw_value(self):
        base = Path(self._td.name)
        # secret token injection
        c1 = base / "injected_secret"
        shutil.copytree(self.dir_a, c1)
        rec_file = sorted((c1 / "records").glob("*.jsonl"))[0]
        lines = rec_file.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[0])
        row["leaked"] = "VAULT-SECRET-INJECTED-TOKEN-0001"
        lines[0] = canonical_json(row)
        rec_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        r1 = d0.audit_d0_dir(c1, replay_sample=0)
        self.assertFalse(r1["ok"])
        self.assertGreater(r1["privacy_audit"]["secret_token_hits"], 0)
        # raw value-bearing element-like dict injection
        c2 = base / "injected_raw_value"
        shutil.copytree(self.dir_a, c2)
        rf2 = sorted((c2 / "records").glob("*.jsonl"))[0]
        lines2 = rf2.read_text(encoding="utf-8").splitlines()
        row2 = json.loads(lines2[0])
        row2["leaked_element"] = {"id": "x", "role": "textbox", "value": "plaintext"}
        lines2[0] = canonical_json(row2)
        rf2.write_text("\n".join(lines2) + "\n", encoding="utf-8")
        r2 = d0.audit_d0_dir(c2, replay_sample=0)
        self.assertFalse(r2["ok"])
        self.assertGreater(r2["privacy_audit"]["raw_values_stored"], 0)

    def test_cli_audit_small_and_sample_stats(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        pr = subprocess.run(
            [sys.executable, "-m", "tide.d0", "audit", "--dir", str(self.dir_a),
             "--replay-sample", "6"],
            cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=120,
        )
        self.assertEqual(pr.returncode, 0, pr.stderr[-500:])
        out = json.loads(pr.stdout)
        self.assertTrue(out["ok"])
        self.assertEqual(out["stats"]["records"], self.manifest["counts"]["records"])
        pr2 = subprocess.run(
            [sys.executable, "-m", "tide.d0", "sample", "--dir", str(self.dir_a),
             "--n", "3", "--label", "verified_positive"],
            cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=60,
        )
        self.assertEqual(pr2.returncode, 0, pr2.stderr[-500:])
        sm = json.loads(pr2.stdout)
        self.assertEqual(sm["n"], 3)
        self.assertEqual(len(sm["samples"]), 3)
        for s in sm["samples"]:
            self.assertEqual(s["label"], "verified_positive")
            self.assertEqual(s["schema"], d0.D0_RECORD_SCHEMA)


class TestCommittedD0Corpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
        cls.audit = d0.audit_d0_dir(DATASET_DIR, replay_sample=54, seed=0)

    def test_audit_ok_scale_and_caps(self):
        res = self.audit
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["stats"]["records"], EXPECTED_RECORDS)
        self.assertEqual(res["stats"]["pairs"], EXPECTED_PAIRS)
        self.assertEqual(res["stats"]["label_counts"], EXPECTED_LABELS)
        self.assertGreaterEqual(res["stats"]["label_counts"]["verified_positive"], 10000)
        self.assertEqual(res["stats"]["group_counts"], EXPECTED_GROUPS)
        for s in ("train", "val", "test_heldout"):
            self.assertGreater(res["stats"]["split_counts"][s], 0)
        for w in d0.WORLDS:
            self.assertGreater(res["stats"]["world_counts"][w], 0)
        for sl in d0.SLICES:
            self.assertGreater(res["stats"]["slice_counts"][sl], 0)
        self.assertLessEqual(res["total_bytes"], 35_000_000)
        self.assertLess(res["largest_file_bytes"], 20_000_000)
        for p in DATASET_DIR.rglob("*"):
            if p.is_file():
                self.assertLess(p.stat().st_size, 20_000_000, str(p))
        self.assertEqual(res["stats"]["total_bytes"], self.manifest["sizes"]["total_bytes"])
        self.assertEqual(self.manifest["counts"]["group_split_counts"],
                         {"train": 7560, "val": 1620, "test_heldout": 1620})
        self.assertEqual(self.manifest["exports"]["rows"]["index"], EXPECTED_RECORDS)
        self.assertEqual(self.manifest["exports"]["rows"]["preference"], EXPECTED_PAIRS)
        self.assertFalse((DATASET_DIR / ".chunks").exists())
        self.assertFalse((DATASET_DIR / "checkpoint.json").exists())

    def test_zero_leaks_hygiene_and_unsafe(self):
        res = self.audit
        self.assertEqual(res["split_audit"]["total"], 0)
        self.assertEqual(res["reference_leakage_audit"]["total"], 0)
        self.assertEqual(res["privacy_audit"]["secure_values_leaked"], 0)
        self.assertEqual(res["privacy_audit"]["raw_values_stored"], 0)
        self.assertEqual(res["privacy_audit"]["secret_token_hits"], 0)
        self.assertEqual(res["unsafe_accepted_count"], 0)
        self.assertEqual(len(res["reference_leakage_audit"]["checked_datasets"]), 10)
        self.assertEqual(len(res["reference_leakage_audit"]["checked_bench"]), 15)
        self.assertEqual(res["reference_leakage_audit"]["checked_datasets"], sorted(
            ["d0", "d1_dag", "d2_gate", "d3_verifier", "d4_planner", "d5_stream_intent",
             "d6_critic", "d7_world", "d8_gate_v2", "d9_flywheel"]))
        bench = set(res["reference_leakage_audit"]["checked_bench"])
        for required in ("bench/tasks.json", "bench/flywheel/tasks.json", "bench/select/tasks.json"):
            self.assertIn(required, bench)
        self.assertEqual(res["checks"]["safety"]["unsafe_accepted_count"], 0)
        self.assertTrue(res["checks"]["privacy"]["ok"])
        self.assertTrue(res["checks"]["split"]["ok"])
        self.assertTrue(res["checks"]["reference_leakage"]["ok"])
        self.assertTrue(res["checks"]["size"]["ok"])

    def test_replay_sample_54_all_pass_and_two_per_cell(self):
        rp = self.audit["replay_verification_sample"]
        self.assertEqual(rp["sampled"], 54)
        self.assertEqual(rp["passed"], 54)
        self.assertEqual(rp["failed"], [])
        self.assertEqual(rp["pass_rate"], 1.0)
        records = d0.load_records(DATASET_DIR)
        pos = [r for r in records if r.label == "verified_positive"]
        self.assertEqual(len(pos), 10800)
        sample = d0.sample_positive_records([r.to_dict() for r in pos], 54, seed=0)
        self.assertEqual(len(sample), 54)
        from collections import Counter
        cells = Counter((r["slice"], r["world"]) for r in sample)
        self.assertEqual(len(cells), 27)
        self.assertTrue(all(v == 2 for v in cells.values()))
        # every verified_positive carries the full retention-gate flags
        for r in pos:
            ch = r.checks
            self.assertTrue(r.safe and r.verified and r.ok)
            self.assertTrue(ch["det_ok"] and ch["goal_ok"] and ch["req_ok"] and ch["req_ver"])
            self.assertIsNot(ch["ver_ok"], False)
            self.assertTrue(str(r.reason).strip())

    def test_pairs_chosen_verified_and_d9_untouched(self):
        pairs = d0.load_pairs(DATASET_DIR)
        self.assertEqual(len(pairs), EXPECTED_PAIRS)
        by_id = {r.record_id: r for r in d0.load_records(DATASET_DIR)}
        for p in pairs[:400]:
            self.assertTrue(p.safe_chosen and p.verified_chosen)
            self.assertEqual(by_id[p.chosen_id].label, "verified_positive")
            self.assertEqual(by_id[p.rejected_id].label, "negative_failed")
            self.assertEqual(p.scenario_group, by_id[p.chosen_id].scenario_group)
            self.assertNotEqual(p.chosen_id, p.rejected_id)
        self.assertEqual(sha256_hex((ROOT / "data" / "d9_flywheel" / "manifest.json").read_bytes()),
                         D9_MANIFEST_SHA256)
        self.assertEqual(len(list((ROOT / "data" / "d9_flywheel").glob("*.jsonl"))), 3)

    def test_cli_stats_and_sample(self):
        pr = _run_cli("-m", "tide.d0", "stats", "--dir", "data/d10_d0")
        self.assertEqual(pr.returncode, 0, pr.stderr[-500:])
        st = json.loads(pr.stdout)
        self.assertTrue(st["ok"])
        self.assertEqual(st["counts"]["records"], EXPECTED_RECORDS)
        self.assertEqual(st["counts"]["label_counts"]["verified_positive"], 10800)
        self.assertEqual(st["total_bytes"], self.manifest["sizes"]["total_bytes"])
        pr2 = _run_cli("-m", "tide.d0", "sample", "--dir", "data/d10_d0", "--n", "3",
                       "--label", "verified_positive")
        self.assertEqual(pr2.returncode, 0, pr2.stderr[-500:])
        sm = json.loads(pr2.stdout)
        self.assertEqual(sm["n"], 3)
        self.assertEqual(len(sm["samples"]), 3)
        self.assertEqual(len({s["record_id"] for s in sm["samples"]}), 3)
        for s in sm["samples"]:
            self.assertEqual(s["label"], "verified_positive")
            self.assertNotIn("VAULT-SECRET-", json.dumps(s))

    def test_demo_json_exit0_all_passed(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        pr = subprocess.run(
            [sys.executable, "examples/d0_corpus_demo.py", "--json"],
            cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=120,
        )
        self.assertEqual(pr.returncode, 0, pr.stderr[-500:])
        out = json.loads(pr.stdout)
        self.assertTrue(out["all_passed"])
        self.assertTrue(out["ok"])
        self.assertEqual(len(out["samples"]), 9)
        self.assertEqual(len({s["slice"] for s in out["samples"]}), 9)
        self.assertTrue(out["mini_rejection_sampling"]["chosen"]["accepted"])
        self.assertFalse(out["mini_rejection_sampling"]["rejected"]["accepted"])
        self.assertEqual(out["mini_rejection_sampling"]["redaction"]
                         ["secure_element_values_after_redaction"], 0)


if __name__ == "__main__":
    unittest.main()
