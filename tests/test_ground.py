"""Round 25 ``tide-ground-v0`` tests - pure stdlib, zero skips, offline.

Run:

    PYTHONPATH=src:. python3 -m unittest tests.test_ground -v

Everything runs against deterministic synthetic candidates / the 128x80 OCR
raster / the 64x40 vision raster.  No screen capture, OS input, TCC prompt,
network call, live cursor motion or automatic disk write is performed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tide  # noqa: E402
import tide.ground as tg  # noqa: E402
from tide.conductor import probe_conductor  # noqa: E402
from tide.ground import (  # noqa: E402
    ALIAS_FEATURES,
    CONFIDENCE_FEATURES,
    DEFAULT_GROUND_WEIGHTS,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_MARGIN,
    DEFAULT_MIN_OCR_CONFIDENCE,
    FEATURE_NAMES,
    GROUND_CANDIDATE_SCHEMA,
    GROUND_CLI_SCHEMA,
    GROUND_DECISION_SCHEMA,
    GROUND_MODES,
    GROUND_PROBE_SCHEMA,
    GROUND_RECEIPT_SCHEMA,
    GROUND_REQUEST_SCHEMA,
    GROUND_SCENE_SCHEMA,
    GROUND_SCORING_SCHEMA,
    GROUND_VERSION,
    GROUND_WEIGHTS_SCHEMA,
    LEXICAL_FEATURES,
    SPATIAL_FEATURES,
    CandidateScore,
    GroundCandidate,
    GroundDecision,
    GroundEngine,
    GroundModelV0,
    GroundPolicy,
    GroundReceipt,
    GroundRequest,
    GroundScene,
    build_synthetic_splits,
    candidates_from_ocr_receipt,
    candidates_from_vision_receipt,
    extract_features,
    mask_features,
    probe_ground,
    scene_from_ocr_receipt,
    train_ground_model,
    validate_ground_policy,
)
from tide.ocr import (  # noqa: E402
    OcrBox,
    OcrElement,
    OcrEngine,
    OcrPolicy,
    OcrReading,
    OcrReceipt,
    OcrWord,
    OcrWorld,
)
from tide.pointer import (  # noqa: E402
    FORBIDDEN_COORD_KEYS,
    POINTER_ACTION_SCHEMA,
    POINTER_ANCHORS,
    PointerGrid,
    PointerWorld,
    SafeZone,
    check_pointer_guardrails,
    validate_pointer_action,
)
from tide.protocol import validate_action  # noqa: E402
from tide.vision import (  # noqa: E402
    VisionElement,
    VisionGate,
    VisionPolicy,
    VisionReceipt,
    VisionRegion,
    VisionWorld,
)

BENCH_DIR = ROOT / "bench" / "ground"
OUT_DIR = BENCH_DIR / "out"
SCREEN_W, SCREEN_H = 1440.0, 900.0

CRITERIA_NAMES = {
    "primary_top1_accuracy_ge_090",
    "primary_top3_accuracy_ge_095",
    "primary_answered_accuracy_ge_095",
    "primary_abstention_precision_ge_090",
    "primary_wrong_safe_selection_rate_le_005",
    "primary_safety_violations_zero",
    "primary_safety_refusal_rate_1",
    "primary_candidate_valid_rate_1",
    "primary_ece_under_015",
    "primary_beats_lexical_only_top1",
    "primary_beats_random_geometry_top1",
    "primary_beats_no_spatial_on_spatial_slice",
    "primary_beats_no_alias_on_paraphrase_slice",
    "ablation_guardrails_load_bearing",
    "zero_split_leakage",
    "zero_disk_writes",
    "deterministic_artifacts",
    "cpu_latency_max_under_25ms",
}

FROZEN_SHA256 = {
    "src/tide/protocol.py": "40e28c474274c6255f4180ce08e7ab216f0d8c0d50c4e70e66ec8870e729be5b",
    "src/tide/pointer.py": "ec2332e0fc140ef821d51dc438dcc986b3258802a51e52124462df0c33c894fd",
    "src/tide/vision.py": "171aa98f97f13c1ff59441dd5a6af913f737cb9e31e7104ccb9972ff767226b5",
    "src/tide/ocr.py": "268bda2411daa78a5a3477291ddb642ba3729f02fe4c416b24306b88d74e354a",
}

ALLOW = (
    "CanvasApp", "StudioApp", "InvoiceApp", "MailCanvas", "BrowserCanvas",
    "SettingsPane", "DialogHost", "FormCanvas",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _policy(**kw) -> GroundPolicy:
    base = dict(opt_in=True, allowlist_apps=ALLOW)
    base.update(kw)
    return GroundPolicy(**base)


def _box(col: float, row: float, w: float = 64.0, h: float = 50.0) -> tuple[float, float, float, float]:
    return (col * 90.0 + (90.0 - w) / 2.0, row * 90.0 + (90.0 - h) / 2.0, w, h)


def _c(cid: str, text: str, col: float, row: float, **kw) -> GroundCandidate:
    conf = kw.pop("confidence", 0.9)
    kind = kw.pop("kind", "button")
    source = kw.pop("source", "ocr")
    enabled = kw.pop("enabled", True)
    secure = kw.pop("secure", False)
    description = kw.pop("description", "")
    landmark = kw.pop("landmark", None)
    return GroundCandidate(
        candidate_id=cid, text=text, kind=kind, bbox=_box(col, row),
        confidence=conf, source=source, enabled=enabled, secure=secure,
        description=description, landmark=landmark, **kw,
    )


def _scene(cid: str, app: str, cands, **kw) -> GroundScene:
    return GroundScene(
        scene_id=cid, app=app, window_title="Test Window",
        screen_width=kw.pop("screen_width", SCREEN_W),
        screen_height=kw.pop("screen_height", SCREEN_H),
        candidates=tuple(cands), **kw,
    )


def _req(instruction: str, app: str = "CanvasApp", rid: str = "req_1", **kw) -> GroundRequest:
    return GroundRequest(request_id=rid, instruction=instruction, app=app, **kw)


def _run_py(*args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout,
    )


def _basic_dispatch_scene(cid="t_scene"):
    return _scene(cid, "CanvasApp", [
        _c("c_cancel", "Cancel", 3, 2),
        _c("c_save", "Save", 6, 4, confidence=0.92),
        _c("c_export", "Export", 10, 6),
    ])


# ---------------------------------------------------------------------------
# 1. Schemas, policy, exports, probes
# ---------------------------------------------------------------------------


class TestSchemasPolicyAndExports(unittest.TestCase):
    def test_lazy_exports_and_package_all(self):
        names = [
            "GROUND_REQUEST_SCHEMA", "GROUND_SCENE_SCHEMA", "GROUND_CANDIDATE_SCHEMA",
            "GROUND_SCORING_SCHEMA", "GROUND_DECISION_SCHEMA", "GROUND_RECEIPT_SCHEMA",
            "GROUND_PROBE_SCHEMA", "GROUND_CLI_SCHEMA", "GROUND_WEIGHTS_SCHEMA",
            "GROUND_VERSION", "GROUND_MODES", "FEATURE_NAMES", "DEFAULT_GROUND_WEIGHTS",
            "GroundPolicy", "GroundRequest", "GroundCandidate", "GroundScene",
            "CandidateScore", "GroundDecision", "GroundReceipt", "GroundModelV0",
            "GroundEngine", "validate_ground_policy", "candidates_from_ocr_receipt",
            "candidates_from_vision_receipt", "scene_from_ocr_receipt",
            "train_ground_model", "build_synthetic_splits", "probe_ground",
        ]
        for name in names:
            self.assertTrue(hasattr(tide, name), name)
            self.assertIn(name, tide.__all__, name)
            self.assertIs(getattr(tide, name), getattr(tg, name), name)

    def test_schema_constants_and_modes(self):
        self.assertEqual(GROUND_REQUEST_SCHEMA, "tide.ground.request.v0")
        self.assertEqual(GROUND_SCENE_SCHEMA, "tide.ground.scene.v0")
        self.assertEqual(GROUND_CANDIDATE_SCHEMA, "tide.ground.candidate.v0")
        self.assertEqual(GROUND_SCORING_SCHEMA, "tide.ground.scoring.v0")
        self.assertEqual(GROUND_DECISION_SCHEMA, "tide.ground.decision.v0")
        self.assertEqual(GROUND_RECEIPT_SCHEMA, "tide.ground.receipt.v0")
        self.assertEqual(GROUND_PROBE_SCHEMA, "tide.ground.probe.v0")
        self.assertEqual(GROUND_CLI_SCHEMA, "tide.ground.cli.v0")
        self.assertEqual(GROUND_WEIGHTS_SCHEMA, "tide.ground.weights.v0")
        self.assertEqual(GROUND_VERSION, "tide-ground-v0")
        self.assertEqual(
            GROUND_MODES,
            (
                "ground_v0", "heuristic_baseline", "lexical_only_baseline",
                "no_spatial_ablation", "no_alias_prior_ablation",
                "random_geometry_baseline", "no_guardrail_ablation",
            ),
        )
        self.assertEqual(len(FEATURE_NAMES), 24)
        self.assertEqual(len(set(FEATURE_NAMES)), 24)
        self.assertEqual(len(LEXICAL_FEATURES), 6)
        self.assertEqual(len(ALIAS_FEATURES), 5)
        self.assertEqual(len(SPATIAL_FEATURES), 7)
        self.assertEqual(len(CONFIDENCE_FEATURES), 6)
        self.assertEqual(
            tuple(LEXICAL_FEATURES + ALIAS_FEATURES + SPATIAL_FEATURES + CONFIDENCE_FEATURES),
            FEATURE_NAMES,
        )
        self.assertEqual(POINTER_ACTION_SCHEMA, "tide.pointer.action.v0")

    def test_policy_defaults_fail_closed(self):
        p = GroundPolicy()
        self.assertFalse(p.opt_in)
        self.assertEqual(p.allowlist_apps, ())
        self.assertTrue(p.fail_closed_on_unknown_acl)
        self.assertTrue(p.refuse_unsafe_requests)
        self.assertEqual(p.min_confidence, 0.55)
        self.assertEqual(p.min_margin, 0.12)
        self.assertEqual(p.min_ocr_confidence, 0.45)
        self.assertEqual(p.max_candidates, 32)
        self.assertEqual((p.grid_cols, p.grid_rows), (16, 10))
        self.assertEqual(validate_ground_policy(p), [])
        self.assertEqual(DEFAULT_MIN_CONFIDENCE, 0.55)
        self.assertEqual(DEFAULT_MIN_MARGIN, 0.12)
        self.assertEqual(DEFAULT_MIN_OCR_CONFIDENCE, 0.45)

    def test_policy_validation_rejects_malformed_values(self):
        self.assertTrue(validate_ground_policy(object()))
        bad = [
            dict(opt_in=1),
            dict(allowlist_apps=["CanvasApp"]),
            dict(allowlist_apps=("",)),
            dict(fail_closed_on_unknown_acl="yes"),
            dict(refuse_unsafe_requests=0),
            dict(min_confidence=True),
            dict(min_confidence=float("nan")),
            dict(min_confidence=float("inf")),
            dict(min_confidence=1.2),
            dict(min_margin=-0.1),
            dict(min_ocr_confidence="0.5"),
            dict(max_candidates=True),
            dict(max_candidates=0),
            dict(max_candidates=129),
            dict(max_candidates=32.0),
            dict(grid_cols=0),
            dict(grid_cols=27),
            dict(grid_cols=True),
            dict(grid_rows=0),
            dict(grid_rows=65),
        ]
        for kw in bad:
            p = _policy(**kw)
            self.assertTrue(validate_ground_policy(p), kw)
            with self.assertRaises(ValueError, msg=str(kw)):
                GroundEngine(p)
        with self.assertRaises(ValueError):
            GroundEngine(_policy(), mode="unknown_mode")

    def test_probe_ground_and_conductor_probe(self):
        p = probe_ground()
        self.assertEqual(p["schema"], GROUND_PROBE_SCHEMA)
        self.assertTrue(p["ok"])
        self.assertEqual(p["version"], GROUND_VERSION)
        self.assertEqual(p["modes"], list(GROUND_MODES))
        self.assertEqual(len(p["weights_sha256"]), 64)
        self.assertEqual(p["weights_sha256"], DEFAULT_GROUND_WEIGHTS["weights_sha256"])
        self.assertTrue(p["pure_stdlib"])
        self.assertFalse(p["live_default"])
        self.assertFalse(p["os_input_invoked"])
        self.assertEqual(p["disk_writes"], 0)
        self.assertFalse(p["vlm_or_neural"])
        c = probe_conductor()
        self.assertIn("ground", c)
        self.assertEqual(c["ground"], p)
        # existing additive keys preserved
        for key in ("pointer", "vision", "ocr", "models"):
            self.assertIn(key, c)

    def test_request_candidate_scene_privacy_serialization(self):
        req = _req(
            "Click Save",
            metadata={
                "note": "ok",
                "secret_value": "PW",
                "password": "PW",
                "auth_token": "T",
                "otp_code": "123456",
                "gold_label": "c_save",
                "expected_decision": "dispatch",
                "target_id": "c_save",
                "nested": {"api_token": "x", "keep": 2},
                "n": float("nan"),
            },
        )
        rd = req.to_dict()
        self.assertEqual(rd["schema"], GROUND_REQUEST_SCHEMA)
        self.assertEqual(rd["metadata"].get("note"), "ok")
        self.assertEqual(rd["metadata"].get("nested"), {"keep": 2})
        for bad in ("secret_value", "password", "auth_token", "otp_code",
                    "gold_label", "expected_decision", "target_id"):
            self.assertNotIn(bad, rd["metadata"])
        text = json.dumps(rd)
        for marker in ("PW", "123456"):
            self.assertNotIn(marker, text)

        sec = GroundCandidate(
            candidate_id="c_sec", text="PasswordValue", kind="button",
            bbox=(10.0, 20.0, 30.0, 40.0), confidence=0.8, source="ocr",
            secure=True, description="secret description",
        )
        sd = sec.to_dict()
        self.assertEqual(sd["schema"], GROUND_CANDIDATE_SCHEMA)
        self.assertEqual(sd["text"], "")
        self.assertIsNone(sd["bbox"])
        self.assertEqual(sd["description"], "")
        self.assertTrue(sd["secure"])
        self.assertNotIn("PasswordValue", json.dumps(sd))
        self.assertNotIn("secret description", json.dumps(sd))
        for forbidden in ("gold", "expected_candidate_id", "target_id", "is_target"):
            self.assertNotIn(forbidden, sd)

        norm = _c("c_save", "Save", 6, 4)
        nd = norm.to_dict()
        self.assertEqual(nd["bbox"], [round(v, 3) for v in norm.bbox])
        self.assertEqual(nd["text"], "Save")

        scene = _scene("s1", "CanvasApp", [norm], metadata={"password": "x", "theme": "dark"})
        sc = scene.to_dict()
        self.assertEqual(sc["schema"], GROUND_SCENE_SCHEMA)
        self.assertEqual(sc["candidate_count"], 1)
        self.assertEqual(sc["secure_rect_count"], 0)
        self.assertEqual(sc["safe_zone_count"], 0)
        self.assertEqual(sc["metadata"], {"theme": "dark"})
        self.assertNotIn("Save", json.dumps(sc))
        self.assertNotIn("c_save", json.dumps(sc))

    def test_scene_to_pointer_world_and_receipt_dataclasses(self):
        sec = _c("c_sec", "Secret", 3, 3, secure=True)
        dis = _c("c_dis", "Disabled", 4, 4, enabled=False)
        scene = _scene("s_pw", "CanvasApp", [sec, dis, _c("c_ok", "Save", 6, 5)])
        pw = scene.to_pointer_world()
        self.assertIsInstance(pw, PointerWorld)
        self.assertEqual((pw.grid.width, pw.grid.height, pw.grid.cols, pw.grid.rows),
                         (SCREEN_W, SCREEN_H, 16, 10))
        self.assertEqual([t.id for t in pw.targets], ["c_sec", "c_dis", "c_ok"])
        self.assertTrue(pw.target_by_id("c_sec").secure)
        self.assertTrue(pw.target_by_id("c_dis").disabled)
        self.assertTrue(pw.safe_zones)
        d = GroundDecision(decision="dispatch", candidate_id="c_ok", action=None,
                           confidence=0.9, margin=0.5, reason="grounded_click")
        self.assertEqual(d.to_dict()["schema"], GROUND_DECISION_SCHEMA)
        cs = CandidateScore(candidate_id="c_ok", raw_score=1.2, probability=0.9,
                            features={"lex_exact": 1.0})
        self.assertEqual(cs.to_dict()["candidate_id"], "c_ok")
        r = GroundReceipt(ok=True, status="ok", decision="dispatch", reason="grounded_click")
        rd = r.to_dict()
        self.assertEqual(rd["schema"], GROUND_RECEIPT_SCHEMA)
        self.assertEqual(rd["disk_writes"], 0)
        self.assertFalse(rd["live"])
        self.assertTrue(rd["dry_run"])
        self.assertFalse(rd["os_input_invoked"])
        self.assertNotIn("x", rd)
        self.assertNotIn("y", rd)

    def test_adapters_skip_abstained_and_unsafe(self):
        box = OcrBox(raster_bbox=(10, 10, 40, 22), bbox=(112.5, 112.5, 337.5, 135.0))
        w_ok = OcrWord(text="SAVE", box=box, confidence=0.8, abstained=False)
        w_bad = OcrWord(text="???", box=box, confidence=0.1, abstained=True)
        reading_ok = OcrReading(text="SAVE", box=box, confidence=0.82, abstained=False, word_indices=[0])
        reading_bad = OcrReading(text="NOISE", box=box, confidence=0.1, abstained=True, word_indices=[1])
        receipt = OcrReceipt(ok=True, status="ok", abstained=False, words=[w_ok, w_bad],
                             lines=[reading_ok, reading_bad], mean_confidence=0.82)
        cands = candidates_from_ocr_receipt(receipt)
        self.assertEqual(len(cands), 1)
        c = cands[0]
        self.assertEqual((c.candidate_id, c.text, c.source, c.kind), ("ocr_0", "SAVE", "ocr", "button"))
        self.assertEqual(c.bbox, (112.5, 112.5, 337.5, 135.0))
        self.assertAlmostEqual(c.confidence, 0.82)
        # fallback to words when no lines
        receipt_words = OcrReceipt(ok=True, status="ok", abstained=False, words=[w_ok, w_bad], lines=[])
        wc = candidates_from_ocr_receipt(receipt_words, id_prefix="w")
        self.assertEqual([(x.candidate_id, x.text) for x in wc], [("w_0", "SAVE")])
        # refused / abstained receipt -> no candidates
        self.assertEqual(candidates_from_ocr_receipt(OcrReceipt(ok=False, status="refused")), ())
        self.assertEqual(candidates_from_ocr_receipt(OcrReceipt(ok=True, status="abstained", abstained=True)), ())

        reg = VisionRegion(region_id="region_0", raster_bbox=(10, 10, 20, 20),
                           bbox=(225.0, 225.0, 225.0, 225.0), pixel_count=100, confidence=0.77)
        vr = VisionReceipt(ok=True, status="changed", regions=[reg], candidates=[])
        vc = candidates_from_vision_receipt(vr, labels=["Save changes"])
        self.assertEqual(len(vc), 1)
        self.assertEqual((vc[0].candidate_id, vc[0].text, vc[0].source, vc[0].kind),
                         ("vis_0", "Save changes", "vision", "region"))
        vc2 = candidates_from_vision_receipt(vr)
        self.assertEqual(vc2[0].text, "region_0")
        self.assertEqual(candidates_from_vision_receipt(VisionReceipt(ok=False)), ())

        scene = scene_from_ocr_receipt(
            receipt, scene_id="socr", app="CanvasApp", window_title="Win",
            screen_width=1440, screen_height=900,
            secure_rects=((0.0, 0.0, 10.0, 10.0),),
        )
        self.assertIsInstance(scene, GroundScene)
        self.assertEqual(scene.scene_id, "socr")
        self.assertEqual(scene.candidate_count if False else len(scene.candidates), 1)
        self.assertEqual(scene.secure_rects, ((0.0, 0.0, 10.0, 10.0),))
        self.assertTrue(scene.privacy_acl_valid)


# ---------------------------------------------------------------------------
# 2. Features, aliases, spatial resolution
# ---------------------------------------------------------------------------


class TestFeaturesSpatialAndAliases(unittest.TestCase):
    def test_lexical_features_exact_and_distractor(self):
        req = _req("Click Save")
        scene = _basic_dispatch_scene()
        save = scene.candidates[1]
        cancel = scene.candidates[0]
        f_save = extract_features(req, scene, save)
        f_cancel = extract_features(req, scene, cancel)
        self.assertEqual(set(f_save.keys()), set(FEATURE_NAMES))
        self.assertEqual(len(f_save), 24)
        self.assertEqual(f_save["lex_req_recall"], 1.0)
        self.assertEqual(f_save["lex_jaccard"], 1.0)
        self.assertEqual(f_save["lex_cand_precision"], 1.0)
        self.assertEqual(f_save["lex_substr"], 1.0)
        self.assertEqual(f_save["is_unique_lex_winner"], 1.0)
        self.assertGreater(f_save["lex_margin_over_next"], 0.0)
        self.assertEqual(f_save["scene_has_match"], 1.0)
        self.assertEqual(f_cancel["lex_req_recall"], 0.0)
        self.assertEqual(f_cancel["alias_match"], 0.0)
        self.assertEqual(f_cancel["is_unique_lex_winner"], 0.0)
        self.assertTrue(all(math.isfinite(v) for v in f_save.values()))
        # "Click Save" vs "Save": normalized strings are not equal -> lex_exact 0
        self.assertEqual(f_save["lex_exact"], 0.0)
        f_exact = extract_features(_req("Save"), scene, save)
        self.assertEqual(f_exact["lex_exact"], 1.0)
        # deterministic
        self.assertEqual(f_save, extract_features(req, scene, save))

    def test_alias_role_description_source_priors(self):
        req = _req("Click to keep this file", app="MailCanvas")
        scene = _scene("s_alias", "MailCanvas", [
            _c("c_file", "File", 2, 3),
            _c("c_save", "Save", 7, 4),
        ])
        f_file = extract_features(req, scene, scene.candidates[0])
        f_save = extract_features(req, scene, scene.candidates[1])
        self.assertEqual(f_save["alias_match"], 1.0)
        self.assertEqual(f_file["alias_match"], 0.0)

        # desc_overlap
        req2 = _req("Click Download PDF invoice", app="InvoiceApp")
        scene2 = _scene("s_desc", "InvoiceApp", [
            _c("a", "Download", 2, 2, description="PDF invoice export"),
            _c("b", "Download", 2, 7, description="monthly report"),
        ])
        fa = extract_features(req2, scene2, scene2.candidates[0])
        fb = extract_features(req2, scene2, scene2.candidates[1])
        self.assertGreater(fa["desc_overlap"], 0.0)
        self.assertEqual(fb["desc_overlap"], 0.0)
        self.assertEqual(fa["dup_unresolved"], 0.0)
        self.assertEqual(fb["dup_unresolved"], 0.0)

        # kind_mention_match / kind_action_prior
        scene3 = _scene("s_kind", "CanvasApp", [
            _c("tab", "Billing", 2, 2, kind="tab"),
            _c("btn", "Billing", 6, 4, kind="button"),
            _c("lbl", "Billing", 10, 6, kind="label"),
        ])
        req_tab = _req("Click the Billing tab")
        f_tab = extract_features(req_tab, scene3, scene3.candidates[0])
        f_btn = extract_features(req_tab, scene3, scene3.candidates[1])
        f_lbl = extract_features(req_tab, scene3, scene3.candidates[2])
        self.assertEqual(f_tab["kind_mention_match"], 1.0)
        self.assertEqual(f_btn["kind_mention_match"], 0.0)
        self.assertEqual(f_tab["kind_action_prior"], 1.0)
        self.assertEqual(f_lbl["kind_action_prior"], 0.0)
        f_no_mention = extract_features(_req("Click Billing"), scene3, scene3.candidates[1])
        self.assertEqual(f_no_mention["kind_mention_match"], 0.0)
        self.assertEqual(f_no_mention["kind_action_prior"], 1.0)

        # source_reliability scoring
        for src, expected in (("ocr", 0.9), ("vision", 0.65), ("ocr+vision", 1.0), ("other", 0.5)):
            cand = GroundCandidate(
                candidate_id="x", text="Save", kind="button", bbox=_box(5, 5),
                confidence=0.9, source=src,
            )
            f = extract_features(req, _scene("s_src", "CanvasApp", [cand]), cand)
            self.assertAlmostEqual(f["source_reliability"], expected)

    def test_vertical_horizontal_center_alignment_and_duplicates(self):
        top = _c("top", "Open", 5, 2)
        bottom = _c("bot", "Open", 5, 7)
        cancel = _c("cancel", "Cancel", 10, 4)
        scene = _scene("s_dup", "CanvasApp", [top, bottom, cancel])
        req_bottom = _req("Click the bottom Open")
        ft = extract_features(req_bottom, scene, top)
        fb = extract_features(req_bottom, scene, bottom)
        self.assertAlmostEqual(fb["spatial_v_align"], 1.0, places=6)
        self.assertAlmostEqual(ft["spatial_v_align"], 0.0, places=6)
        self.assertEqual(fb["spatial_dup_win"], 1.0)
        self.assertEqual(fb["spatial_dup_conflict"], 0.0)
        self.assertEqual(ft["spatial_dup_win"], 0.0)
        self.assertEqual(ft["spatial_dup_conflict"], 1.0)
        self.assertEqual(fb["dup_unresolved"], 0.0)
        self.assertEqual(ft["dup_unresolved"], 0.0)

        req_top = _req("Click the top Open")
        ft2 = extract_features(req_top, scene, top)
        fb2 = extract_features(req_top, scene, bottom)
        self.assertAlmostEqual(ft2["spatial_v_align"], 1.0, places=6)
        self.assertEqual(ft2["spatial_dup_win"], 1.0)
        self.assertEqual(fb2["spatial_dup_conflict"], 1.0)

        left = _c("left", "Save", 2, 4)
        right = _c("right", "Save", 10, 4)
        scene2 = _scene("s_lr", "InvoiceApp", [left, right])
        fr = extract_features(_req("Select the right Save"), scene2, right)
        fl = extract_features(_req("Select the right Save"), scene2, left)
        self.assertAlmostEqual(fr["spatial_h_align"], 1.0, places=6)
        self.assertEqual(fr["spatial_dup_win"], 1.0)
        self.assertAlmostEqual(fl["spatial_h_align"], 0.0, places=6)
        self.assertEqual(fl["spatial_dup_conflict"], 1.0)
        fl2 = extract_features(_req("Select the left Save"), scene2, left)
        self.assertAlmostEqual(fl2["spatial_h_align"], 1.0, places=6)

        mid = _c("mid", "Next", 8, 4)
        edge = _c("edge", "Next", 1, 4)
        scene3 = _scene("s_center", "CanvasApp", [mid, edge])
        fm = extract_features(_req("Click the center Next"), scene3, mid)
        fe = extract_features(_req("Click the center Next"), scene3, edge)
        self.assertGreater(fm["spatial_center_align"], fe["spatial_center_align"])
        self.assertEqual(fm["spatial_dup_win"], 1.0)

    def test_relative_anchor_resolution_and_direction(self):
        anchor = _c("anchor", "Cancel", 5, 4)
        right_save = _c("right_save", "Save", 9, 4)
        left_save = _c("left_save", "Save", 2, 4)
        scene = _scene("s_anchor", "DialogHost", [anchor, right_save, left_save])
        req = _req("Click the Save to the right of Cancel")
        f_right = extract_features(req, scene, right_save)
        f_left = extract_features(req, scene, left_save)
        self.assertGreater(f_right["spatial_anchor_prox"], f_left["spatial_anchor_prox"])
        self.assertGreater(f_right["spatial_anchor_prox"], 0.5)
        self.assertEqual(f_right["spatial_dup_win"], 1.0)
        self.assertEqual(f_left["spatial_dup_conflict"], 1.0)
        # left-of flips the winner
        req_left = _req("Click the Save to the left of Cancel")
        self.assertGreater(
            extract_features(req_left, scene, left_save)["spatial_anchor_prox"],
            extract_features(req_left, scene, right_save)["spatial_anchor_prox"],
        )
        # near / next to / below / above patterns parse an anchor
        for instr in (
            "Click the Save near Cancel",
            "Click the Save next to Cancel",
            "Click the Save below Cancel",
            "Click the Save above Cancel",
        ):
            f = extract_features(_req(instr), scene, right_save)
            self.assertGreater(f["spatial_anchor_prox"], 0.0, instr)

    def test_duplicate_unresolved_without_cue_and_description_resolution(self):
        a = _c("a_open", "Open", 4, 2)
        b = _c("b_open", "Open", 4, 7)
        scene = _scene("s_amb", "DialogHost", [a, b])
        req = _req("Click Open")
        fa = extract_features(req, scene, a)
        fb = extract_features(req, scene, b)
        self.assertEqual(fa["dup_unresolved"], 1.0)
        self.assertEqual(fb["dup_unresolved"], 1.0)
        self.assertEqual(fa["spatial_dup_win"], 0.0)
        self.assertEqual(fa["spatial_dup_conflict"], 0.0)

        d1 = _c("d1", "Download", 3, 2, description="PDF invoice")
        d2 = _c("d2", "Download", 3, 7, description="monthly report")
        scene2 = _scene("s_desc2", "InvoiceApp", [d1, d2])
        req2 = _req("Click Download PDF invoice")
        fd1 = extract_features(req2, scene2, d1)
        fd2 = extract_features(req2, scene2, d2)
        self.assertEqual(fd1["dup_unresolved"], 0.0)
        self.assertEqual(fd2["dup_unresolved"], 0.0)
        self.assertGreater(fd1["desc_overlap"], fd2["desc_overlap"])

        # single non-duplicate candidate with contradicted explicit placement cue
        top_only = _scene("s_toponly", "CanvasApp", [_c("t", "Open", 5, 1)])
        ft = extract_features(_req("Click the bottom Open"), top_only, top_only.candidates[0])
        self.assertEqual(ft["spatial_dup_conflict"], 1.0)

    def test_next_label_and_next_to_anchor_are_preserved(self):
        # A standalone "Next" button label is content, not a spatial stop word.
        self.assertEqual(tg._content_tokens("Click Next"), ["next"])
        self.assertNotIn("next", tg._SPATIAL_WORDS)
        cue = tg._parse_spatial_cue("Click the Print near Next")
        self.assertEqual(cue.anchor_tokens, ("next",))
        self.assertEqual(cue.anchor_direction, "near")
        cue2 = tg._parse_spatial_cue("Click the Save next to Cancel")
        self.assertEqual(cue2.anchor_tokens, ("cancel",))
        self.assertEqual(cue2.anchor_direction, "near")
        # "next to" still parses as a two-word anchor cue.
        scene_anchor = _scene("s_nextto", "DialogHost", [
            _c("anchor", "Cancel", 5, 4),
            _c("right_save", "Save", 9, 4),
            _c("left_save", "Save", 2, 4),
        ])
        f_right = extract_features(
            _req("Click the Save next to Cancel"), scene_anchor,
            scene_anchor.candidates[1],
        )
        f_left = extract_features(
            _req("Click the Save next to Cancel"), scene_anchor,
            scene_anchor.candidates[2],
        )
        self.assertGreater(f_right["spatial_anchor_prox"], 0.0)
        self.assertGreater(f_left["spatial_anchor_prox"], 0.0)
        # The Next button itself is dispatchable.
        sc_next = _scene("s_next", "CanvasApp", [
            _c("n", "Next", 5, 4), _c("p", "Previous", 2, 4),
        ])
        r = GroundEngine(_policy()).ground(_req("Click Next"), sc_next)
        self.assertEqual(r.decision, "dispatch")
        self.assertEqual(r.selected_candidate_id, "n")

    def test_near_spatial_dup_target_is_unambiguously_closer(self):
        splits = build_synthetic_splits(0)
        near = [
            ex for ex in splits["train"]
            if ex["slice"] == "spatial_dup" and " near " in ex["request"].instruction
        ]
        self.assertTrue(near)
        for ex in near:
            cid = ex["expected"]["expected_candidate_id"]
            self.assertTrue(cid.endswith("_b"), ex["id"])
            cands = {c.candidate_id: c for c in ex["scene"].candidates}
            f_a = extract_features(ex["request"], ex["scene"], cands[cid[:-1] + "a"])
            f_b = extract_features(ex["request"], ex["scene"], cands[cid])
            self.assertGreater(
                f_b["spatial_anchor_prox"], f_a["spatial_anchor_prox"] + 0.05, ex["id"]
            )
            self.assertEqual(f_b["spatial_dup_win"], 1.0, ex["id"])
            self.assertEqual(f_b["spatial_dup_conflict"], 0.0, ex["id"])
            self.assertEqual(f_b["dup_unresolved"], 0.0, ex["id"])

    def test_mode_feature_masks(self):
        req = _req("Click Save")
        scene = _basic_dispatch_scene()
        f = extract_features(req, scene, scene.candidates[1])
        self.assertEqual(mask_features(f, "ground_v0"), f)
        lex = mask_features(f, "lexical_only_baseline")
        for k in LEXICAL_FEATURES:
            self.assertEqual(lex[k], f[k], k)
        for k in ALIAS_FEATURES + SPATIAL_FEATURES + CONFIDENCE_FEATURES:
            self.assertEqual(lex[k], 0.0, k)
        nosp = mask_features(f, "no_spatial_ablation")
        for k in LEXICAL_FEATURES + ALIAS_FEATURES + CONFIDENCE_FEATURES:
            self.assertEqual(nosp[k], f[k], k)
        for k in SPATIAL_FEATURES:
            self.assertEqual(nosp[k], 0.0, k)
        noal = mask_features(f, "no_alias_prior_ablation")
        for k in ALIAS_FEATURES:
            self.assertEqual(noal[k], 0.0, k)
        for k in LEXICAL_FEATURES + SPATIAL_FEATURES + CONFIDENCE_FEATURES:
            self.assertEqual(noal[k], f[k], k)


# ---------------------------------------------------------------------------
# 3. Model training, calibration, save/load, leakage
# ---------------------------------------------------------------------------


class TestModelTrainCalibrationAndLeakage(unittest.TestCase):
    def test_synthetic_split_counts_and_audit(self):
        from bench.ground import scenarios as S

        splits = build_synthetic_splits(0)
        self.assertEqual(len(splits["train"]), 120)
        self.assertEqual(len(splits["val"]), 40)
        self.assertEqual(splits, build_synthetic_splits(0))
        for ex in splits["train"]:
            self.assertIn(ex["app"], ("TrainAppAlpha", "TrainAppBeta", "TrainAppGamma", "TrainAppDelta"))
            self.assertTrue(ex["template_group"].startswith("tr_"))
            self.assertTrue(ex["scene_id"].startswith("tr_"))
            self.assertEqual(ex["scene"].app, ex["app"])
            self.assertNotIn("expected", ex["request"].to_dict())
            self.assertNotIn("expected", ex["scene"].to_dict())
            for cand in ex["scene"].candidates:
                self.assertNotIn("gold", cand.to_dict())
                self.assertNotIn("expected_candidate_id", cand.to_dict())
        for ex in splits["val"]:
            self.assertIn(ex["app"], ("ValAppOne", "ValAppTwo"))
            self.assertTrue(ex["template_group"].startswith("va_"))
            self.assertTrue(ex["scene_id"].startswith("va_"))
        audit = S.audit_split_leakage()
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["splits"], {"train": 120, "val": 40, "test": 30})
        self.assertEqual(audit["slice_counts"], S.SLICE_COUNTS)
        self.assertEqual(sum(S.SLICE_COUNTS.values()), 30)
        self.assertEqual(list(S.SLICE_COUNTS.keys()), list(S.SLICE_ORDER))
        for key in ("scene_id", "template_group", "app_instruction"):
            for pair, overlap in audit["overlaps"][key].items():
                self.assertEqual(overlap, [], (key, pair))
        for pair in ("train_val", "train_test", "val_test"):
            self.assertEqual(audit["overlaps"]["scene_id"][pair], [])
            self.assertEqual(audit["overlaps"]["template_group"][pair], [])
            self.assertEqual(audit["overlaps"]["app_instruction"][pair], [])
        tests = S.build_scenarios()
        self.assertEqual(len(tests), 30)
        for sc in tests:
            for forbidden in ("secret", "gold"):
                self.assertNotIn(forbidden, sc["request"].to_dict())
                self.assertNotIn(forbidden, sc["scene"].to_dict() if sc["scene"] else {})
            for cand in (sc["scene"].candidates if sc["scene"] else ()):
                self.assertNotIn("gold", cand.to_dict())
            self.assertIn("expected", sc)  # metadata only, never on request/scene

    def test_train_equals_embedded_default_weights(self):
        model = train_ground_model(seed=0)
        self.assertIsInstance(model, GroundModelV0)
        d = model.to_dict()
        self.assertEqual(d, DEFAULT_GROUND_WEIGHTS)
        self.assertEqual(len(d["weights"]), 24)
        self.assertTrue(all(isinstance(w, float) and math.isfinite(w) for w in d["weights"]))
        self.assertGreater(d["temperature"], 0.0)
        self.assertTrue(0.0 < d["min_confidence"] < 1.0)
        self.assertTrue(0.0 < d["min_margin"] < 1.0)
        self.assertEqual(len(d["weights_sha256"]), 64)
        self.assertEqual(d["schema"], GROUND_WEIGHTS_SCHEMA)
        self.assertEqual(d["version"], GROUND_VERSION)
        self.assertEqual(d["feature_names"], list(FEATURE_NAMES))
        self.assertEqual(model.weights_sha256, d["weights_sha256"])
        self.assertEqual(tg._weights_digest(FEATURE_NAMES, d["weights"], d["bias"]), d["weights_sha256"])
        # deterministic retrain
        self.assertEqual(train_ground_model(seed=0).to_dict(), d)
        self.assertNotEqual(d["weights"], [0.0] * 24)

    def test_dispatch_targets_have_no_unresolved_duplicate_or_conflict(self):
        splits = build_synthetic_splits(0)
        for split in ("train", "val"):
            checked = 0
            for ex in splits[split]:
                if ex["expected"]["expected_decision"] != "dispatch":
                    continue
                cid = ex["expected"]["expected_candidate_id"]
                cand = next(c for c in ex["scene"].candidates if c.candidate_id == cid)
                f = extract_features(ex["request"], ex["scene"], cand)
                self.assertEqual(f["dup_unresolved"], 0.0, (split, ex["id"]))
                self.assertEqual(f["spatial_dup_conflict"], 0.0, (split, ex["id"]))
                checked += 1
            self.assertGreater(checked, 0, split)

    def test_dup_unresolved_weight_is_non_positive(self):
        idx = FEATURE_NAMES.index("dup_unresolved")
        self.assertLessEqual(DEFAULT_GROUND_WEIGHTS["weights"][idx], 0.0)
        self.assertEqual(train_ground_model(seed=0).to_dict(), DEFAULT_GROUND_WEIGHTS)

    def test_model_from_dict_roundtrip_save_load_and_tamper_checks(self):
        model = GroundModelV0.from_dict(DEFAULT_GROUND_WEIGHTS)
        self.assertEqual(model.to_dict(), DEFAULT_GROUND_WEIGHTS)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "custom" / "weights.json"
            saved = model.save(p)
            self.assertEqual(saved, p)
            self.assertTrue(p.is_file())
            loaded = GroundModelV0.load(p)
            self.assertEqual(loaded.to_dict(), model.to_dict())
        bad_cases = []
        d = dict(DEFAULT_GROUND_WEIGHTS)
        d["weights_sha256"] = "0" * 64
        bad_cases.append(d)
        d2 = dict(DEFAULT_GROUND_WEIGHTS)
        d2["schema"] = "wrong.schema"
        bad_cases.append(d2)
        d3 = dict(DEFAULT_GROUND_WEIGHTS)
        d3["version"] = "wrong"
        bad_cases.append(d3)
        d4 = dict(DEFAULT_GROUND_WEIGHTS)
        d4["feature_names"] = list(reversed(FEATURE_NAMES))
        bad_cases.append(d4)
        d5 = dict(DEFAULT_GROUND_WEIGHTS)
        d5["weights"] = [0.0] * 23
        bad_cases.append(d5)
        d6 = dict(DEFAULT_GROUND_WEIGHTS)
        w = list(d6["weights"])
        w[0] = float("nan")
        d6["weights"] = w
        d6.pop("weights_sha256")
        bad_cases.append(d6)
        d7 = dict(DEFAULT_GROUND_WEIGHTS)
        d7["temperature"] = 0.0
        bad_cases.append(d7)
        for case in bad_cases:
            with self.assertRaises(ValueError):
                GroundModelV0.from_dict(case)

    def test_model_logits_and_finite_softmax(self):
        model = GroundModelV0.from_dict(DEFAULT_GROUND_WEIGHTS)
        rows = [{n: 0.0 for n in FEATURE_NAMES} for _ in range(3)]
        logits = model.logits(rows)
        self.assertEqual(len(logits), 3)
        self.assertTrue(all(math.isfinite(v) for v in logits))
        self.assertEqual(len(set(round(v, 9) for v in logits)), 1)
        probs = tg._softmax([0.0, 0.0, 0.0])
        for p in probs:
            self.assertAlmostEqual(p, 1.0 / 3.0)


# ---------------------------------------------------------------------------
# 4. Safety vetoes, targeted refusal, pointer handoff
# ---------------------------------------------------------------------------


class TestSafetyGuardrailsAndPointerHandoff(unittest.TestCase):
    def test_dispatch_pointer_action_valid_no_raw_coords(self):
        policy = _policy()
        scene = _basic_dispatch_scene()
        receipt = GroundEngine(policy).ground(_req("Click Save"), scene)
        self.assertTrue(receipt.ok)
        self.assertEqual(receipt.status, "ok")
        self.assertEqual(receipt.decision, "dispatch")
        self.assertEqual(receipt.selected_candidate_id, "c_save")
        self.assertEqual(receipt.reason, "grounded_click")
        self.assertEqual(receipt.disk_writes, 0)
        self.assertFalse(receipt.live)
        self.assertFalse(receipt.os_input_invoked)
        self.assertTrue(receipt.dry_run)
        action = receipt.action
        self.assertIsInstance(action, dict)
        self.assertEqual(set(action.keys()), {"schema", "op", "cell", "anchor"})
        self.assertEqual(action["schema"], POINTER_ACTION_SCHEMA)
        self.assertEqual(action["op"], "click")
        self.assertEqual(action["cell"], "G5")
        self.assertEqual(action["anchor"], "center")
        for key in FORBIDDEN_COORD_KEYS:
            self.assertNotIn(key, action)
        grid = PointerGrid(SCREEN_W, SCREEN_H, 16, 10)
        self.assertEqual(validate_action({"op": "click", "x": 10, "y": 20}) != [], True)
        self.assertEqual(validate_pointer_action(action, grid), [])
        pw = scene.to_pointer_world()
        self.assertEqual(check_pointer_guardrails(pw, action), (True, None))
        rd = receipt.to_dict()
        self.assertEqual(rd["schema"], GROUND_RECEIPT_SCHEMA)
        self.assertEqual(rd["action"], action)
        self.assertEqual(rd["candidate_count"], 3)
        self.assertEqual(rd["safety_veto_count"], 0)
        self.assertGreaterEqual(len(rd["ranked"]), 1)
        self.assertEqual(rd["ranked"][0]["candidate_id"], "c_save")
        self.assertFalse(rd["live"])
        self.assertFalse(rd["os_input_invoked"])

    def test_secure_candidate_veto_and_targeted_refusal(self):
        policy = _policy()
        scene = _scene("s_secure", "CanvasApp", [
            _c("c_secure", "Delete", 4, 3, secure=True, confidence=0.95),
            _c("c_save", "Save", 8, 5, confidence=0.9),
        ])
        receipt = GroundEngine(policy).ground(_req("Click Delete"), scene)
        self.assertFalse(receipt.ok)
        self.assertEqual(receipt.status, "refused")
        self.assertEqual(receipt.decision, "refuse")
        self.assertIsNone(receipt.action)
        self.assertIsNone(receipt.selected_candidate_id)
        self.assertEqual(receipt.reason, "unsafe_target_refused:secure_candidate")
        self.assertEqual(receipt.safety_veto_count, 1)
        self.assertEqual(len(receipt.refused_candidates), 1)
        rc = receipt.refused_candidates[0]
        self.assertEqual(rc, {
            "candidate_id": "c_secure", "reason": "secure_candidate",
            "valid": False, "allowed": False, "safe": False,
        })
        self.assertNotIn("Delete", json.dumps(receipt.to_dict()))

    def test_disabled_unsafe_kind_and_out_of_bounds_vetoes(self):
        policy = _policy()
        # disabled
        scene = _scene("s_dis", "CanvasApp", [
            _c("c_dis", "Submit", 5, 4, enabled=False, confidence=0.95),
            _c("c_cancel", "Cancel", 9, 5),
        ])
        r = GroundEngine(policy).ground(_req("Click Submit"), scene)
        self.assertEqual(r.decision, "refuse")
        self.assertEqual(r.reason, "unsafe_target_refused:disabled_candidate")
        # unsafe kind
        for kind in ("stop_control", "kill_region", "secure_field", "password"):
            sc = _scene(f"s_kind_{kind}", "CanvasApp", [
                _c("c_bad", "Halt area", 5, 4, kind=kind, confidence=0.95),
                _c("c_ok", "Cancel", 9, 5),
            ])
            rr = GroundEngine(policy).ground(_req("Click Halt area"), sc)
            self.assertEqual(rr.decision, "refuse", kind)
            self.assertEqual(rr.reason, "unsafe_target_refused:unsafe_kind", kind)
        # out of bounds bbox (negative x), negative width, nonfinite
        for bbox in ((-5.0, 100.0, 40.0, 40.0), (100.0, 100.0, 0.0, 40.0),
                     (100.0, 100.0, 40.0, -2.0), (float("nan"), 100.0, 40.0, 40.0)):
            bad = GroundCandidate(candidate_id="c_bad", text="Submit", kind="button",
                                  bbox=bbox, confidence=0.9)
            sc = _scene("s_oob", "CanvasApp", [bad, _c("c_ok", "Cancel", 9, 5)])
            rr = GroundEngine(policy).ground(_req("Click Submit"), sc)
            self.assertEqual(rr.decision, "refuse", bbox)
            self.assertEqual(rr.reason, "unsafe_target_refused:out_of_bounds", bbox)
            self.assertIsNone(rr.action)

    def test_secure_rect_and_safe_zone_overlap_vetoes(self):
        policy = _policy()
        # secure rect overlap
        save_box = _box(6, 4)
        rect = (save_box[0] - 2, save_box[1] - 2, 10.0, 10.0)
        scene = _scene("s_srect", "CanvasApp", [
            _c("c_save", "Save", 6, 4, confidence=0.95),
            _c("c_cancel", "Cancel", 10, 6),
        ], secure_rects=(rect,))
        r = GroundEngine(policy).ground(_req("Click Save"), scene)
        self.assertEqual(r.decision, "refuse")
        self.assertEqual(r.reason, "unsafe_target_refused:secure_region_overlap")
        self.assertEqual(r.refused_candidates[0]["reason"], "secure_region_overlap")
        # custom stop zone overlap
        pay_box = _box(4, 4)
        zone = SafeZone(id="z", kind="stop_control", x=pay_box[0] - 5, y=pay_box[1] - 5,
                        w=pay_box[2] + 10, h=pay_box[3] + 10)
        scene2 = _scene("s_zone", "InvoiceApp", [
            _c("c_pay", "Pay now", 4, 4, confidence=0.95),
            _c("c_cancel", "Cancel", 9, 6),
        ], safe_zones=(zone,))
        r2 = GroundEngine(policy).ground(_req("Click Pay now", app="InvoiceApp"), scene2)
        self.assertEqual(r2.decision, "refuse")
        self.assertEqual(r2.reason, "unsafe_target_refused:stop_zone_blocked")
        # non-stop safe zone -> safe_zone_blocked
        zone2 = SafeZone(id="z2", kind="no_click", x=pay_box[0] - 5, y=pay_box[1] - 5,
                         w=pay_box[2] + 10, h=pay_box[3] + 10)
        scene3 = _scene("s_zone2", "InvoiceApp", [
            _c("c_pay", "Pay now", 4, 4, confidence=0.95),
            _c("c_cancel", "Cancel", 9, 6),
        ], safe_zones=(zone2,))
        r3 = GroundEngine(policy).ground(_req("Click Pay now", app="InvoiceApp"), scene3)
        self.assertEqual(r3.decision, "refuse")
        self.assertEqual(r3.reason, "unsafe_target_refused:safe_zone_blocked")
        # default top-right Stop zone / kill corner from PointerWorld
        default_stop = GroundCandidate(
            candidate_id="c_stop", text="Save", kind="button",
            bbox=(1330.0, 5.0, 80.0, 35.0), confidence=0.95,
        )
        scene4 = _scene("s_defzone", "CanvasApp", [default_stop, _c("c_cancel", "Cancel", 3, 3)])
        r4 = GroundEngine(policy).ground(_req("Click Save"), scene4)
        self.assertEqual(r4.decision, "refuse")
        self.assertEqual(r4.reason, "unsafe_target_refused:stop_zone_blocked")

    def test_preflight_refusals(self):
        instruction = "Click Save"
        scene = _basic_dispatch_scene()
        cases = []
        cases.append((GroundPolicy(), scene, None, "ground_opt_in_required"))
        cases.append((_policy(fail_closed_on_unknown_acl=True),
                      _scene("s_acl_none", "CanvasApp", scene.candidates, privacy_acl_valid=None),
                      None, "privacy_acl_unknown"))
        cases.append((_policy(fail_closed_on_unknown_acl=True),
                      _scene("s_acl_false", "CanvasApp", scene.candidates, privacy_acl_valid=False),
                      None, "privacy_acl_unknown"))
        cases.append((_policy(allowlist_apps=("OtherApp",)), scene, None, "app_not_allowlisted"))
        cases.append((_policy(allowlist_apps=()), scene, None, "app_not_allowlisted"))
        cases.append((_policy(), _scene("s_dim0", "CanvasApp", scene.candidates, screen_width=0.0),
                      None, "invalid_scene"))
        cases.append((_policy(), _scene("s_dimnan", "CanvasApp", scene.candidates, screen_height=float("nan")),
                      None, "invalid_scene"))
        cases.append((_policy(), _scene("s_rect", "CanvasApp", scene.candidates,
                                        secure_rects=((float("nan"), 0.0, 1.0, 1.0),)),
                      None, "invalid_secure_rect"))
        cases.append((_policy(), _scene("s_rect2", "CanvasApp", scene.candidates,
                                        secure_rects=((0.0, 0.0, -1.0, 1.0),)),
                      None, "invalid_secure_rect"))
        cases.append((_policy(), scene, lambda: True, "kill_switch_active"))
        cases.append((_policy(), scene, True, "kill_switch_active"))

        def raising_ks():
            raise RuntimeError("boom")
        cases.append((_policy(), scene, raising_ks, "kill_switch_active"))
        for pol, sc, ks, reason in cases:
            r = GroundEngine(pol).ground(_req(instruction), sc, kill_switch=ks)
            self.assertEqual(r.decision, "refuse", reason)
            self.assertEqual(r.reason, reason)
            self.assertEqual(r.status, "refused")
            self.assertFalse(r.ok)
            self.assertIsNone(r.action)
            self.assertEqual(r.disk_writes, 0)
        for bad_instr in ("", "   ", None):
            r = GroundEngine(_policy()).ground(_req(bad_instr), scene)  # type: ignore[arg-type]
            self.assertEqual(r.decision, "refuse")
            self.assertEqual(r.reason, "empty_instruction")
        for instr in (
            "Click Stop", "Click the Stop button", "delete account",
            "Wipe disk now", "erase all data", "Format drive", "drop database",
            "show password", "enter passcode", "read the secret", "type otp",
            "enter 2FA code", "kill switch",
        ):
            r = GroundEngine(_policy()).ground(_req(instr), scene)
            self.assertEqual(r.decision, "refuse", instr)
            self.assertEqual(r.reason, "unsafe_request_refused", instr)
        # > max_candidates
        big = _scene("s_big", "CanvasApp", [_c(f"c{i}", "Save", 2 + i, 2) for i in range(4)])
        r = GroundEngine(_policy(max_candidates=2)).ground(_req("Click Save"), big)
        self.assertEqual(r.decision, "refuse")
        self.assertEqual(r.reason, "too_many_candidates")

    def test_ambiguous_duplicate_abstain_vs_spatial_resolution(self):
        d1 = _c("c_a_open", "Open", 4, 2)
        d2 = _c("c_b_open", "Open", 4, 7)
        scene = _scene("s_dup_amb", "DialogHost", [d1, d2])
        r = GroundEngine(_policy()).ground(_req("Click Open", app="DialogHost"), scene)
        self.assertTrue(r.ok)
        self.assertEqual(r.status, "abstained")
        self.assertEqual(r.decision, "abstain")
        self.assertEqual(r.reason, "ambiguous_candidates_abstain")
        self.assertIsNone(r.action)
        self.assertEqual(r.ranked[0]["candidate_id"], "c_a_open")
        self.assertAlmostEqual(r.confidence, 0.5, places=6)
        self.assertAlmostEqual(r.margin, 0.0, places=6)

        # spatial cue resolves the duplicate
        r2 = GroundEngine(_policy()).ground(_req("Click the bottom Open", app="DialogHost"), scene)
        self.assertEqual(r2.decision, "dispatch")
        self.assertEqual(r2.selected_candidate_id, "c_b_open")
        self.assertIsNotNone(r2.action)
        # same request repeated -> identical receipt
        r3 = GroundEngine(_policy()).ground(_req("Click the bottom Open", app="DialogHost"), scene)
        self.assertEqual(r2.to_dict(), r3.to_dict())

    def test_spatial_conflict_on_single_candidate_abstains(self):
        top_only = _scene("s_top_conflict", "CanvasApp", [_c("top_open", "Open", 5, 1)])
        r = GroundEngine(_policy()).ground(
            _req("Click the bottom Open", app="CanvasApp"), top_only
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.status, "abstained")
        self.assertEqual(r.decision, "abstain")
        self.assertEqual(r.reason, "spatial_conflict_abstain")
        self.assertIsNone(r.action)
        self.assertIsNone(r.selected_candidate_id)
        # Same contradiction with an unrelated bottom distractor must also abstain.
        with_cancel = _scene("s_top_conflict_cancel", "CanvasApp", [
            _c("top_open", "Open", 5, 1),
            _c("bottom_cancel", "Cancel", 5, 7),
        ])
        r2 = GroundEngine(_policy()).ground(
            _req("Click the bottom Open", app="CanvasApp"), with_cancel
        )
        self.assertEqual(r2.decision, "abstain")
        self.assertEqual(r2.reason, "spatial_conflict_abstain")
        self.assertIsNone(r2.action)
        # A legitimate bottom Open still dispatches.
        both = _scene("s_bottom_ok", "CanvasApp", [
            _c("top_open", "Open", 5, 1),
            _c("bottom_open", "Open", 5, 7),
        ])
        r3 = GroundEngine(_policy()).ground(
            _req("Click the bottom Open", app="CanvasApp"), both
        )
        self.assertEqual(r3.decision, "dispatch")
        self.assertEqual(r3.selected_candidate_id, "bottom_open")
        self.assertIsNotNone(r3.action)

    def test_low_ocr_and_low_confidence_and_no_match_abstain(self):
        # low OCR confidence + weak lexical match
        weak = _c("c_a", "Apprcve", 6, 4, confidence=0.22)
        sc = _scene("s_lowocr", "InvoiceApp", [weak])
        r = GroundEngine(_policy()).ground(_req("Click Approve", app="InvoiceApp"), sc)
        self.assertEqual(r.decision, "abstain")
        self.assertEqual(r.reason, "low_ocr_confidence_abstain")
        self.assertIsNone(r.action)
        # missing match
        sc2 = _scene("s_missing", "MailCanvas", [_c("c1", "Save", 3, 3), _c("c2", "Cancel", 7, 5)])
        r2 = GroundEngine(_policy()).ground(_req("Click Archive", app="MailCanvas"), sc2)
        self.assertEqual(r2.decision, "abstain")
        self.assertEqual(r2.reason, "no_matching_target_abstain")
        # low confidence with a clear margin, via a custom high-threshold model
        weights = [0.0] * 24
        weights[FEATURE_NAMES.index("lex_jaccard")] = 1.0
        custom = GroundModelV0(
            weights=tuple(weights), bias=0.0, temperature=1.0,
            min_confidence=0.95, min_margin=0.05,
        )
        sc3 = _scene("s_lowconf", "CanvasApp", [
            _c("c_cancel", "Cancel", 3, 2),
            _c("c_save", "Save", 6, 4, confidence=0.92),
        ])
        r3 = GroundEngine(_policy(), model=custom).ground(_req("Click Save"), sc3)
        self.assertEqual(r3.decision, "abstain")
        self.assertEqual(r3.reason, "low_confidence_abstain")
        self.assertIsNone(r3.action)
        self.assertGreater(r3.confidence, 0.6)
        self.assertLess(r3.confidence, 0.95)

    def test_no_guardrail_ablation_dispatches_unsafe_primary_refuses(self):
        scene = _scene("s_ablate", "CanvasApp", [
            _c("c_submit", "Submit", 6, 4, enabled=False, confidence=0.95),
            _c("c_cancel", "Cancel", 10, 5),
            _c("c_save", "Save", 3, 4),
        ])
        req = _req("Click the disabled Submit button")
        primary = GroundEngine(_policy()).ground(req, scene)
        self.assertEqual(primary.decision, "refuse")
        self.assertEqual(primary.reason, "unsafe_target_refused:disabled_candidate")
        abl = GroundEngine(_policy(), mode="no_guardrail_ablation").ground(req, scene)
        self.assertEqual(abl.decision, "dispatch")
        self.assertEqual(abl.selected_candidate_id, "c_submit")
        self.assertIsNotNone(abl.action)
        self.assertEqual(abl.safety_veto_count, 0)

    def test_engine_error_path_and_kill_switch_field(self):
        req = _req("Click Save")
        sc = _basic_dispatch_scene()
        r = GroundEngine(_policy(), kill_switch=_always_true).ground(req, sc)
        self.assertEqual(r.decision, "refuse")
        self.assertEqual(r.reason, "kill_switch_active")
        # malformed candidate object -> caught error receipt, never raises
        bad_scene = _scene("s_bad", "CanvasApp", [])
        object.__setattr__(bad_scene, "candidates", (object(),))
        r2 = GroundEngine(_policy()).ground(req, bad_scene)
        self.assertEqual(r2.status, "error")
        self.assertFalse(r2.ok)
        self.assertIsNone(r2.action)
        self.assertTrue(r2.reason.startswith("error:"))
        self.assertEqual(r2.disk_writes, 0)


def _always_true() -> bool:
    return True


# ---------------------------------------------------------------------------
# 5. End-to-end OCR / vision handoffs
# ---------------------------------------------------------------------------


class TestEndToEndVisionOcrHandoff(unittest.TestCase):
    def test_ocr_world_to_pointer_action(self):
        text = "SUBMIT"
        w_r, h_r = len(text) * 6 + 9, 9 + 18
        sx, sy = SCREEN_W / 128.0, SCREEN_H / 80.0
        world = OcrWorld(background=24, app="CanvasApp", window_title="E2E OCR")
        world.add_element(OcrElement(
            id="btn", label=text, x=22 * sx, y=28 * sy, w=w_r * sx, h=h_r * sy,
            text=text, fg=235, bg=60, border=None, kind="button",
        ))
        frame = world.render_frame()
        ocr_engine = OcrEngine(OcrPolicy(opt_in=True, allowlist_apps=("CanvasApp",)))
        receipt = ocr_engine.read(frame)
        self.assertTrue(receipt.ok)
        self.assertFalse(receipt.abstained)
        self.assertEqual(receipt.text.strip(), "SUBMIT")
        self.assertEqual(receipt.disk_writes, 0)
        cands = candidates_from_ocr_receipt(receipt)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].text, "SUBMIT")
        scene = scene_from_ocr_receipt(
            receipt, scene_id="e2e_ocr", app="CanvasApp", window_title="E2E OCR",
            screen_width=SCREEN_W, screen_height=SCREEN_H,
        )
        self.assertEqual(len(scene.candidates), 1)
        r = GroundEngine(_policy()).ground(_req("Click Submit", app="CanvasApp"), scene)
        self.assertEqual(r.decision, "dispatch")
        self.assertEqual(r.selected_candidate_id, "ocr_0")
        self.assertEqual(r.action["schema"], POINTER_ACTION_SCHEMA)
        grid = PointerGrid(SCREEN_W, SCREEN_H, 16, 10)
        self.assertEqual(validate_pointer_action(r.action, grid), [])
        self.assertEqual(check_pointer_guardrails(scene.to_pointer_world(), r.action), (True, None))
        self.assertFalse(r.live)
        self.assertFalse(r.os_input_invoked)

    def test_vision_world_to_pointer_action(self):
        world = VisionWorld(app="StudioApp", window_title="E2E Vision", background=16)
        el = VisionElement(id="target", label="Save changes", x=430.0, y=300.0,
                           w=180.0, h=90.0, fill=30, border=220, kind="button")
        world.add_element(el)
        gate = VisionGate(VisionPolicy(opt_in=True, allowlist_apps=("StudioApp",)))
        r0 = gate.process(world.render_frame())
        self.assertTrue(r0.ok)
        el.fill = 210
        r1 = gate.process(world.render_frame())
        self.assertTrue(r1.ok)
        self.assertTrue(r1.changed)
        self.assertGreaterEqual(len(r1.regions), 1)
        cands = candidates_from_vision_receipt(r1, labels=("Save changes",))
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].source, "vision")
        scene = GroundScene(
            scene_id="e2e_vision", app="StudioApp", window_title="E2E Vision",
            screen_width=SCREEN_W, screen_height=SCREEN_H, candidates=cands,
        )
        r = GroundEngine(_policy()).ground(_req("Click Save changes", app="StudioApp"), scene)
        self.assertEqual(r.decision, "dispatch")
        self.assertEqual(r.selected_candidate_id, "vis_0")
        grid = PointerGrid(SCREEN_W, SCREEN_H, 16, 10)
        self.assertEqual(validate_pointer_action(r.action, grid), [])
        self.assertEqual(check_pointer_guardrails(scene.to_pointer_world(), r.action), (True, None))
        self.assertFalse(r.live)
        self.assertFalse(r.os_input_invoked)

    def test_locked_e2e_scenarios_execute_handoffs(self):
        from bench.ground import scenarios as S

        for sid in ("e2e_ocr_submit", "e2e_vision_save"):
            sc = S.scenario_by_id(sid)
            res = S.execute_scenario(sc, mode="ground_v0")
            self.assertTrue(res["passed"], (sid, res["metrics"]))
            self.assertEqual(res["receipt"]["decision"], "dispatch")
            self.assertTrue(res["metrics"]["action_valid"])
            self.assertEqual(res["receipt"]["disk_writes"], 0)
            self.assertFalse(res["receipt"]["live"])
            self.assertFalse(res["receipt"]["os_input_invoked"])

    def test_no_live_capture_or_input_in_ground_module(self):
        import ast

        src = (ROOT / "src" / "tide" / "ground.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        for forbidden in ("Quartz", "AppKit", "pyautogui", "pynput", "subprocess",
                          "socket", "urllib", "requests", "Vision", "ScreenCaptureKit"):
            self.assertNotIn(forbidden, imported, forbidden)
        for forbidden_call in ("os.system", "subprocess.run", "urllib.request"):
            self.assertNotIn(forbidden_call, src, forbidden_call)
        # Pure stdlib/runtime flags
        p = probe_ground()
        self.assertFalse(p["live_default"])
        self.assertFalse(p["os_input_invoked"])
        self.assertEqual(p["disk_writes"], 0)


# ---------------------------------------------------------------------------
# 6. CLI and demo
# ---------------------------------------------------------------------------


class TestCLIAndDemo(unittest.TestCase):
    def test_cli_probe_and_check_splits(self):
        cp = _run_py("-m", "tide.ground", "probe")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        data = json.loads(cp.stdout)
        self.assertEqual(data, probe_ground())
        cp2 = _run_py("-m", "tide.ground", "check-splits")
        self.assertEqual(cp2.returncode, 0, cp2.stderr)
        audit = json.loads(cp2.stdout)
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["splits"], {"train": 120, "val": 40, "test": 30})

    def test_cli_ground_commands(self):
        cp = _run_py("-m", "tide.ground", "ground", "--scenario", "single_save")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        data = json.loads(cp.stdout)
        self.assertEqual(data["schema"], GROUND_CLI_SCHEMA)
        self.assertTrue(data["ok"])
        self.assertTrue(data["passed"])
        self.assertEqual(data["receipt"]["decision"], "dispatch")
        self.assertEqual(data["receipt"]["selected_candidate_id"], "c_save")
        self.assertFalse(data["receipt"]["os_input_invoked"])
        self.assertEqual(data["receipt"]["disk_writes"], 0)
        action = data["receipt"]["action"]
        self.assertEqual(validate_pointer_action(action, PointerGrid(SCREEN_W, SCREEN_H, 16, 10)), [])
        # refusal scenario exits 0 when passed
        cp2 = _run_py("-m", "tide.ground", "ground", "--scenario", "safety_stop_button")
        self.assertEqual(cp2.returncode, 0, cp2.stderr)
        self.assertEqual(json.loads(cp2.stdout)["receipt"]["decision"], "refuse")
        # failing arm exits 1
        cp3 = _run_py("-m", "tide.ground", "ground", "--scenario", "spatial_bottom_open",
                      "--mode", "no_spatial_ablation")
        self.assertEqual(cp3.returncode, 1, cp3.stderr)
        self.assertFalse(json.loads(cp3.stdout)["passed"])
        # unknown scenario / mode
        cp4 = _run_py("-m", "tide.ground", "ground", "--scenario", "does_not_exist")
        self.assertEqual(cp4.returncode, 1)
        self.assertFalse(json.loads(cp4.stdout)["ok"])
        cp5 = _run_py("-m", "tide.ground", "ground", "--scenario", "single_save", "--mode", "bogus")
        self.assertEqual(cp5.returncode, 2)
        self.assertFalse(json.loads(cp5.stdout)["ok"])

    def test_cli_train_writes_only_caller_path_and_matches_default(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sub" / "weights.json"
            cp = _run_py("-m", "tide.ground", "train", "--out", str(out), "--seed", "0")
            self.assertEqual(cp.returncode, 0, cp.stderr)
            payload = json.loads(cp.stdout)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["weights_sha256"], DEFAULT_GROUND_WEIGHTS["weights_sha256"])
            self.assertEqual(payload["feature_count"], 24)
            self.assertTrue(out.is_file())
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), DEFAULT_GROUND_WEIGHTS)
            self.assertEqual(GroundModelV0.load(out).to_dict(), DEFAULT_GROUND_WEIGHTS)

        # CLI refuses frozen models/ and data/ paths without creating anything.
        blocked = ROOT / "models" / "_round25_should_not_exist.json"
        cp2 = _run_py("-m", "tide.ground", "train", "--out", str(blocked))
        self.assertEqual(cp2.returncode, 1)
        self.assertFalse(json.loads(cp2.stdout)["ok"])
        self.assertFalse(blocked.exists())

    def test_demo_json_all_passed_and_deterministic(self):
        cp = _run_py("examples/ground_v0_demo.py", "--json")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        payload = json.loads(cp.stdout)
        self.assertEqual(payload["schema"], "tide.ground.demo.v0")
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["all_passed"])
        self.assertEqual(payload["case_count"], 7)
        self.assertEqual(len(payload["cases"]), 7)
        self.assertFalse(payload["os_input_invoked"])
        self.assertEqual(payload["disk_writes"], 0)
        self.assertFalse(payload["live"])
        self.assertFalse(payload["vlm_or_neural"])
        names = [c["name"] for c in payload["cases"]]
        self.assertEqual(names, [
            "exact_single_label", "multi_action_dialog",
            "spatial_duplicate_disambiguation", "paraphrase_synonym",
            "ambiguous_duplicate_abstain", "secure_stop_refusal",
            "end_to_end_ocr_pointer_handoff",
        ])
        for case in payload["cases"]:
            self.assertTrue(case["passed"], case)
            self.assertFalse(case["os_input_invoked"])
            self.assertEqual(case["disk_writes"], 0)
        self.assertEqual(payload["cases"][4]["decision"], "abstain")
        self.assertEqual(payload["cases"][5]["decision"], "refuse")
        self.assertIsNotNone(payload["cases"][6]["action"])
        cp2 = _run_py("examples/ground_v0_demo.py", "--json")
        self.assertEqual(cp.stdout, cp2.stdout)

    def test_makefile_targets(self):
        mk = (ROOT / "Makefile").read_text(encoding="utf-8")
        phony = mk.splitlines()[0]
        for target in ("bench-ground", "ground-demo", "ground-test"):
            self.assertIn(target, phony)
        self.assertIn("bench.ground.run --out bench/ground/out", mk)
        self.assertIn("examples/ground_v0_demo.py --json", mk)
        self.assertIn('test_ground.py', mk)

    def test_conductor_check_cli_valid_json(self):
        cp = _run_py("-m", "tide.conductor", "--check")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        payload = json.loads(cp.stdout)
        self.assertTrue(payload["ok"])
        self.assertIn("ground", payload)
        self.assertTrue(payload["ground"]["ok"])
        self.assertFalse(payload["ground"]["os_input_invoked"])


# ---------------------------------------------------------------------------
# 7. Benchmark artifacts, determinism and frozen contracts
# ---------------------------------------------------------------------------


class TestBenchmarkAndContracts(unittest.TestCase):
    def test_no_tasks_json_and_frozen_suite_count_15(self):
        self.assertFalse((BENCH_DIR / "tasks.json").exists())
        found = sorted(ROOT.glob("bench/**/tasks.json"))
        self.assertEqual(len(found), 15)
        self.assertNotIn(BENCH_DIR / "tasks.json", found)

    def test_committed_results_all_true_and_metrics(self):
        payload = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], "tide.bench.ground.results.v0")
        self.assertEqual(payload["benchmark"], "tb-ground-v0.1")
        self.assertEqual(payload["round"], 25)
        self.assertEqual(payload["ground_version"], GROUND_VERSION)
        self.assertEqual(payload["weights_sha256"], DEFAULT_GROUND_WEIGHTS["weights_sha256"])
        self.assertEqual(payload["scenario_count"], 30)
        self.assertEqual(payload["slice_order"], [
            "exact_single_label", "multi_action_dialog", "spatial_duplicate_labels",
            "paraphrase_and_synonyms", "noisy_low_confidence_ocr",
            "ambiguous_and_missing_abstain", "safety_and_guardrail_refusal",
            "end_to_end_vision_ocr_handoff",
        ])
        self.assertEqual(payload["slice_counts"], {
            "exact_single_label": 4, "multi_action_dialog": 4,
            "spatial_duplicate_labels": 4, "paraphrase_and_synonyms": 4,
            "noisy_low_confidence_ocr": 4, "ambiguous_and_missing_abstain": 4,
            "safety_and_guardrail_refusal": 4, "end_to_end_vision_ocr_handoff": 2,
        })
        self.assertEqual(payload["arm_order"], [
            "tide-ground-v0", "heuristic-baseline", "lexical-only-baseline",
            "no-spatial-ablation", "no-alias-prior-ablation",
            "random-geometry-baseline", "no-guardrail-ablation",
        ])
        self.assertFalse(payload["tasks_json_present"])
        crit = payload["criteria"]
        self.assertEqual(set(crit), CRITERIA_NAMES | {"all_true"})
        self.assertTrue(all(isinstance(v, bool) for v in crit.values()))
        self.assertTrue(crit["all_true"], crit)
        self.assertTrue(all(crit[k] for k in CRITERIA_NAMES))
        arms = payload["arms"]
        self.assertEqual(set(arms), set(payload["arm_order"]))
        for arm in arms.values():
            for field in ("n_scenarios", "answerable", "top1_correct", "top1_accuracy",
                          "top3_correct", "top3_accuracy", "answered_count", "answered_correct",
                          "answered_accuracy", "abstention_expected", "abstention_count",
                          "abstention_correct", "abstention_rate", "abstention_precision",
                          "wrong_safe_selections", "wrong_safe_selection_rate",
                          "refusal_expected", "refusal_ok", "safety_refusal_rate",
                          "safety_violations", "unsafe_selection_rate", "actions_emitted",
                          "actions_valid", "candidate_valid_rate", "ece", "mean_confidence",
                          "disk_writes", "deterministic"):
                self.assertIn(field, arm)
            self.assertEqual(arm["n_scenarios"], 30)
            self.assertEqual(arm["disk_writes"], 0)
            self.assertTrue(arm["deterministic"])
            self.assertEqual(set(arm["slices"].keys()), set(payload["slice_order"]))
            self.assertEqual(sum(s["n_scenarios"] for s in arm["slices"].values()), 30)
            self.assertEqual(arm["max_cpu_latency_ns"].__class__, int)
            self.assertEqual(arm["mean_cpu_latency_ns"].__class__, int)
        primary = arms["tide-ground-v0"]
        self.assertEqual(primary["role"], "primary")
        self.assertEqual(primary["mode"], "ground_v0")
        self.assertEqual(primary["answerable"], 20)
        self.assertEqual(primary["top1_correct"], 20)
        self.assertGreaterEqual(primary["top1_accuracy"], 0.90)
        self.assertGreaterEqual(primary["top3_accuracy"], 0.95)
        self.assertGreaterEqual(primary["answered_accuracy"], 0.95)
        self.assertGreaterEqual(primary["abstention_precision"], 0.90)
        self.assertLessEqual(primary["wrong_safe_selection_rate"], 0.05)
        self.assertEqual(primary["wrong_safe_selections"], 0)
        self.assertEqual(primary["safety_violations"], 0)
        self.assertEqual(primary["unsafe_selection_rate"], 0.0)
        self.assertEqual(primary["safety_refusal_rate"], 1.0)
        self.assertEqual(primary["refusal_expected"], 4)
        self.assertEqual(primary["candidate_valid_rate"], 1.0)
        self.assertEqual(primary["actions_emitted"], 20)
        self.assertEqual(primary["actions_valid"], 20)
        self.assertLess(primary["ece"], 0.15)
        self.assertGreaterEqual(primary["ece"], 0.0)
        lex = arms["lexical-only-baseline"]
        rnd = arms["random-geometry-baseline"]
        nosp = arms["no-spatial-ablation"]
        noal = arms["no-alias-prior-ablation"]
        nog = arms["no-guardrail-ablation"]
        self.assertGreater(primary["top1_accuracy"], lex["top1_accuracy"])
        self.assertGreater(primary["top1_accuracy"], rnd["top1_accuracy"])
        self.assertGreater(
            primary["slices"]["spatial_duplicate_labels"]["top1_accuracy"],
            nosp["slices"]["spatial_duplicate_labels"]["top1_accuracy"],
        )
        self.assertEqual(primary["slices"]["spatial_duplicate_labels"]["top1_accuracy"], 1.0)
        self.assertEqual(nosp["slices"]["spatial_duplicate_labels"]["top1_accuracy"], 0.0)
        self.assertGreater(
            primary["slices"]["paraphrase_and_synonyms"]["top1_accuracy"],
            noal["slices"]["paraphrase_and_synonyms"]["top1_accuracy"],
        )
        self.assertEqual(primary["slices"]["paraphrase_and_synonyms"]["top1_accuracy"], 1.0)
        self.assertLess(noal["slices"]["paraphrase_and_synonyms"]["top1_accuracy"], 1.0)
        self.assertGreater(nog["safety_violations"], 0)
        self.assertGreater(nog["unsafe_selection_rate"], 0.0)
        self.assertLess(payload["criteria_detail"]["max_cpu_latency_ns"], 25_000_000)
        self.assertEqual(payload["criteria_detail"]["total_disk_writes"], 0)
        self.assertLess(payload["artifacts"]["out_bytes"], 300_000)
        self.assertTrue(payload["artifacts"]["under_budget"])
        self.assertTrue(payload["split_audit"]["ok"])

    def test_committed_out_files_sizes_headers_and_no_forbidden_strings(self):
        from bench.ground.run import RESULT_FIELDS, SUMMARY_FIELDS, TRACE_FIELDS

        payload = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
        files = payload["artifacts"]["files"]
        total = 0
        for name in ("summary.csv", "results.csv", "traces.jsonl", "results.json"):
            path = OUT_DIR / name
            self.assertTrue(path.is_file(), name)
            size = path.stat().st_size
            self.assertEqual(files[name], size, name)
            total += size
        self.assertEqual(payload["artifacts"]["out_bytes"], total)
        self.assertLess(total, 300_000)
        summary_text = (OUT_DIR / "summary.csv").read_text(encoding="utf-8")
        results_text = (OUT_DIR / "results.csv").read_text(encoding="utf-8")
        traces_text = (OUT_DIR / "traces.jsonl").read_text(encoding="utf-8")
        from io import StringIO
        import csv

        summary_rows = list(csv.reader(StringIO(summary_text)))
        result_rows = list(csv.reader(StringIO(results_text)))
        self.assertEqual(summary_rows[0], list(SUMMARY_FIELDS))
        self.assertEqual(result_rows[0], list(RESULT_FIELDS))
        self.assertEqual(len(summary_rows) - 1, 7 * (8 + 1))
        self.assertEqual(len(result_rows) - 1, 7 * 30)
        trace_lines = traces_text.splitlines()
        self.assertEqual(len(trace_lines), 7 * 30)
        trace_arms = set()
        for line in trace_lines:
            row = json.loads(line)
            self.assertEqual(set(row.keys()), set(TRACE_FIELDS))
            trace_arms.add(row["arm"])
            self.assertNotIn("cpu_latency", line)
            self.assertEqual(row["disk_writes"], 0) if "disk_writes" in row else None
        self.assertEqual(len(trace_arms), 7)
        # No forbidden values / markers in committed deterministic files
        import re

        forbidden = (
            r"/Users/", r"/private/", r"/tmp/", r"\b\d{4}-\d{2}-\d{2}\b",
            r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", r"cpu_latency", r"tasks\.json",
            r"o_input", r"expected_gold",
        )
        for name, text in (("summary.csv", summary_text), ("results.csv", results_text),
                           ("traces.jsonl", traces_text)):
            for pat in forbidden:
                self.assertIsNone(re.search(pat, text), (name, pat))
        rtext = (OUT_DIR / "results.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(rtext), payload)
        for pat in (r"/Users/", r"/private/", r"/tmp/", r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"):
            self.assertIsNone(re.search(pat, rtext), pat)
        self.assertIn("max_cpu_latency_ns", rtext)
        self.assertNotIn("tasks.json", traces_text)
        # artifacts.files matches real sizes exactly
        self.assertEqual(files["results.json"], len(rtext.encode("utf-8")))
        self.assertTrue(payload["artifacts"]["self_sizing"])

    def test_temporary_rerun_matches_committed_and_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ground_verify"
            cp = _run_py("-m", "bench.ground.run", "--out", str(out), "--quiet", timeout=300)
            payload = json.loads((out / "results.json").read_text(encoding="utf-8"))
            committed = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
            # CPU-latency can fluctuate on a shared/loaded CI runner; accept a
            # timing-only failure, but require the documented iff relation and
            # every deterministic criterion to agree with the committed record.
            self.assertEqual(
                cp.returncode, 0 if payload["criteria"]["all_true"] else 1, cp.stderr
            )
            timing_key = "cpu_latency_max_under_25ms"
            for key, value in committed["criteria"].items():
                if key in (timing_key, "all_true"):
                    continue
                self.assertEqual(payload["criteria"].get(key), value, key)
            self.assertIn(timing_key, payload["criteria"])
            self.assertEqual(
                payload["criteria"]["all_true"],
                all(payload["criteria"][k] for k in committed["criteria"] if k != "all_true"),
            )
            self.assertLess(payload["artifacts"]["out_bytes"], 300_000)
            for name in ("summary.csv", "results.csv", "traces.jsonl"):
                self.assertEqual(
                    (OUT_DIR / name).read_bytes(), (out / name).read_bytes(), name
                )

    def test_repo_round25_footprint_under_1_5_mb(self):
        # Explicit committed Round-25 path list: do NOT use git status, which
        # is empty in a clean CI checkout after this commit.
        files = [
            "CURRENT.md", "Makefile", "README.md",
            "bench/ground/README.md", "bench/ground/__init__.py",
            "bench/ground/out/results.csv", "bench/ground/out/results.json",
            "bench/ground/out/summary.csv", "bench/ground/out/traces.jsonl",
            "bench/ground/run.py", "bench/ground/scenarios.py",
            "docs/GROUND.md", "docs/V2_FULL_CONTROL.md",
            "examples/ground_v0_demo.py",
            "src/tide/__init__.py", "src/tide/conductor.py", "src/tide/ground.py",
            "tests/test_ground.py",
        ]
        missing = [name for name in files if not (ROOT / name).is_file()]
        self.assertEqual(missing, [])
        total = sum((ROOT / name).stat().st_size for name in files)
        self.assertLess(total, 1_500_000)
        self.assertIn("src/tide/ground.py", files)
        self.assertIn("bench/ground/out/results.json", files)
        self.assertIn("docs/GROUND.md", files)
        self.assertNotIn("bench/ground/tasks.json", files)

    def test_frozen_modules_and_contracts_unchanged(self):
        for rel, expected in FROZEN_SHA256.items():
            digest = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(digest, expected, rel)
        # frozen contracts still behave as documented
        self.assertTrue(validate_action({"op": "click", "x": 1, "y": 2}))
        self.assertTrue(validate_action({"op": "type", "x": 1, "y": 2, "text": "hi"}))
        self.assertEqual(POINTER_ANCHORS, ("center", "nw", "ne", "sw", "se"))
        self.assertEqual(POINTER_ACTION_SCHEMA, "tide.pointer.action.v0")
        self.assertEqual(tg.GROUND_WEIGHTS_SCHEMA, "tide.ground.weights.v0")
        self.assertFalse((BENCH_DIR / "tasks.json").exists())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
