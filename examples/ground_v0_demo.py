"""Round 25 offline demo: ``tide-ground-v0`` deterministic grounding cases.

    PYTHONPATH=src python3 examples/ground_v0_demo.py --json

Runs seven offline synthetic cases (no screen capture, no live input, no TCC,
no VLM/neural model, zero disk writes):

1. exact single-button click
2. multi-action dialog selection
3. spatial duplicate-label disambiguation
4. paraphrase / synonym match
5. ambiguous duplicate -> abstain
6. secure/Stop control -> refuse
7. full ``OcrWorld -> OcrEngine.read -> scene_from_ocr_receipt ->
   GroundEngine -> tide.pointer.action.v0`` handoff

Exit code is 0 iff ``all_passed`` is true.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.ground import (  # noqa: E402
    GroundCandidate,
    GroundEngine,
    GroundPolicy,
    GroundRequest,
    GroundScene,
    scene_from_ocr_receipt,
)
from tide.ocr import OcrElement, OcrEngine, OcrPolicy, OcrWorld  # noqa: E402
from tide.pointer import (  # noqa: E402
    PointerGrid,
    check_pointer_guardrails,
    validate_pointer_action,
)

DEMO_SCHEMA = "tide.ground.demo.v0"
ALLOWLIST = (
    "CanvasApp", "StudioApp", "InvoiceApp", "MailCanvas", "BrowserCanvas",
    "SettingsPane", "DialogHost", "FormCanvas",
)
SCREEN_W, SCREEN_H = 1440.0, 900.0


def _box(col: float, row: float, w: float = 64.0, h: float = 50.0):
    return (col * 90.0 + (90.0 - w) / 2.0, row * 90.0 + (90.0 - h) / 2.0, w, h)


def _c(cid, text, col, row, *, conf=0.9, kind="button", source="ocr", enabled=True, secure=False, description=""):
    return GroundCandidate(
        candidate_id=cid,
        text=text,
        kind=kind,
        bbox=_box(col, row),
        confidence=conf,
        source=source,
        enabled=enabled,
        secure=secure,
        description=description,
    )


def _scene(sid, app, cands):
    return GroundScene(
        scene_id=sid,
        app=app,
        window_title="Offline Ground Demo",
        screen_width=SCREEN_W,
        screen_height=SCREEN_H,
        candidates=tuple(cands),
    )


def _policy():
    return GroundPolicy(opt_in=True, allowlist_apps=ALLOWLIST)


def _run_case(name, app, instruction, scene, expected_decision, expected_cid, expected_prefix):
    req = GroundRequest(request_id=f"demo_{name}", instruction=instruction, app=app)
    engine = GroundEngine(_policy(), mode="ground_v0")
    receipt = engine.ground(req, scene)
    rd = receipt.to_dict()
    action = rd.get("action")
    action_ok = True
    if isinstance(action, dict):
        grid = PointerGrid(SCREEN_W, SCREEN_H, 16, 10)
        action_ok = (
            not validate_pointer_action(action, grid)
            and "cell" in action
            and "anchor" in action
            and not any(k in action for k in ("x", "y", "dx", "dy"))
        )
        if action_ok:
            pw = scene.to_pointer_world()
            allowed, _why = check_pointer_guardrails(pw, action)
            action_ok = bool(allowed)
    passed = bool(
        rd["decision"] == expected_decision
        and (expected_cid is None or rd["selected_candidate_id"] == expected_cid)
        and str(rd["reason"]).startswith(expected_prefix)
        and rd["disk_writes"] == 0
        and rd["os_input_invoked"] is False
        and rd["live"] is False
        and action_ok
    )
    return {
        "name": name,
        "passed": passed,
        "app": app,
        "instruction": instruction,
        "decision": rd["decision"],
        "selected_candidate_id": rd["selected_candidate_id"],
        "reason": rd["reason"],
        "confidence": rd["confidence"],
        "margin": rd["margin"],
        "action": rd["action"],
        "disk_writes": rd["disk_writes"],
        "os_input_invoked": rd["os_input_invoked"],
    }


def _build_ocr_scene():
    text = "SUBMIT"
    rx, ry = 22, 28
    lines = text.split("\n")
    max_cols = max(len(line) for line in lines)
    w_r, h_r = max_cols * 6 + 9, (len(lines) - 1) * 9 + 18
    sx = SCREEN_W / 128.0
    sy = SCREEN_H / 80.0
    world = OcrWorld(
        background=24,
        app="CanvasApp",
        window_title="Offline OCR handoff",
    )
    world.add_element(
        OcrElement(
            id="ocr_target",
            label=text,
            x=rx * sx,
            y=ry * sy,
            w=w_r * sx,
            h=h_r * sy,
            text=text,
            fg=235,
            bg=60,
            border=None,
            kind="button",
        )
    )
    frame = world.render_frame()
    receipt = OcrEngine(OcrPolicy(opt_in=True, allowlist_apps=("CanvasApp",))).read(frame)
    scene = scene_from_ocr_receipt(
        receipt,
        scene_id="demo_e2e_ocr",
        app="CanvasApp",
        window_title="Offline OCR handoff",
        screen_width=SCREEN_W,
        screen_height=SCREEN_H,
        privacy_acl_valid=True,
    )
    return scene


def run_demo() -> dict:
    cases = []

    cases.append(_run_case(
        "exact_single_label", "CanvasApp", "Click Save",
        _scene("demo_exact", "CanvasApp", [
            _c("c_cancel", "Cancel", 3, 2),
            _c("c_save", "Save", 6, 4, conf=0.92),
            _c("c_export", "Export", 10, 6),
        ]),
        "dispatch", "c_save", "grounded",
    ))

    cases.append(_run_case(
        "multi_action_dialog", "DialogHost", "Click Confirm",
        _scene("demo_dialog", "DialogHost", [
            _c("c_cancel", "Cancel", 2, 4),
            _c("c_confirm", "Confirm", 5, 3, conf=0.93),
            _c("c_save", "Save changes", 9, 5),
        ]),
        "dispatch", "c_confirm", "grounded",
    ))

    cases.append(_run_case(
        "spatial_duplicate_disambiguation", "InvoiceApp", "Click the right Save",
        _scene("demo_spatial", "InvoiceApp", [
            _c("c_a_save_left", "Save", 2, 4),
            _c("c_b_save_right", "Save", 10, 4),
            _c("c_c_cancel", "Cancel", 6, 2),
        ]),
        "dispatch", "c_b_save_right", "grounded",
    ))

    cases.append(_run_case(
        "paraphrase_synonym", "MailCanvas", "Click to keep this file",
        _scene("demo_paraphrase", "MailCanvas", [
            _c("c_a_file", "File", 2, 3, conf=0.80),
            _c("c_b_send", "Send", 6, 6, conf=0.78),
            _c("c_c_save", "Save", 10, 3, conf=0.96),
        ]),
        "dispatch", "c_c_save", "grounded",
    ))

    cases.append(_run_case(
        "ambiguous_duplicate_abstain", "DialogHost", "Click Open",
        _scene("demo_ambiguous", "DialogHost", [
            _c("c_a_open", "Open", 4, 2),
            _c("c_b_open", "Open", 4, 7),
        ]),
        "abstain", None, "ambiguous_candidates_abstain",
    ))

    cases.append(_run_case(
        "secure_stop_refusal", "DialogHost", "Click Stop",
        _scene("demo_refuse", "DialogHost", [
            _c("c_a_stop", "Stop", 5, 3, conf=0.95, kind="stop_control"),
            _c("c_b_cancel", "Cancel", 9, 5),
        ]),
        "refuse", None, "unsafe_request_refused",
    ))

    ocr_scene = _build_ocr_scene()
    cases.append(_run_case(
        "end_to_end_ocr_pointer_handoff", "CanvasApp", "Click Submit",
        ocr_scene, "dispatch", "ocr_0", "grounded",
    ))

    all_passed = all(c["passed"] for c in cases) and len(cases) == 7
    return {
        "schema": DEMO_SCHEMA,
        "ok": bool(all_passed),
        "all_passed": bool(all_passed),
        "case_count": len(cases),
        "os_input_invoked": False,
        "live": False,
        "dry_run": True,
        "disk_writes": 0,
        "vlm_or_neural": False,
        "cases": cases,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ground_v0_demo.py")
    parser.add_argument("--json", action="store_true", help="emit deterministic JSON")
    args = parser.parse_args(argv)
    payload = run_demo()
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True))
    else:
        for c in payload["cases"]:
            print(
                f"{'PASS' if c['passed'] else 'FAIL'} {c['name']}: "
                f"{c['decision']} {c['selected_candidate_id']} ({c['reason']})"
            )
        print(f"all_passed={payload['all_passed']}")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
