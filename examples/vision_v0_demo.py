"""Round 23 ``tide-vision-v0`` offline demo: ``--json``, zero screen capture.

    PYTHONPATH=src python3 examples/vision_v0_demo.py --json

Seven deterministic offline cases over the synthetic 64x40 ``VisionWorld``
raster: static skip, noise/cursor-blink filter, popup -> valid pointer-grid
candidate, secure password masking, Stop-zone refusal, ACL/allowlist fail
closed, and the double-opt-in ``MacVisionAdapter(live=False)`` dry-run plus
read-only ``probe_vision()``.  Pure stdlib; nothing calls the OS, a capture
API, TCC, the pointer, or the filesystem for screenshots.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.vision import (  # noqa: E402
    VISION_MODES,
    MacVisionAdapter,
    VisionElement,
    VisionGate,
    VisionPolicy,
    VisionWorld,
    probe_vision,
    validate_vision_policy,
)
from tide.pointer import check_pointer_guardrails, validate_pointer_action  # noqa: E402

SECRET = "DEMO-SECRET-PW-4719"


def _policy(**kw) -> VisionPolicy:
    base = dict(opt_in=True, allowlist_apps=("CanvasApp",))
    base.update(kw)
    return VisionPolicy(**base)


def _world() -> VisionWorld:
    w = VisionWorld(app="CanvasApp", window_title="Vision demo")
    w.add_element(VisionElement("toolbar", "Toolbar", 90.0, 45.0, 1260.0, 90.0, fill=48, border=90, kind="toolbar"))
    w.add_element(VisionElement("save", "Save", 450.0, 360.0, 270.0, 90.0, fill=180, border=220, kind="button"))
    w.add_element(VisionElement("panel", "Panel", 225.0, 540.0, 540.0, 270.0, fill=40, border=80, kind="panel"))
    return w


def _gate(world: VisionWorld, **kw) -> VisionGate:
    gate = VisionGate(_policy(**kw), pointer_world=world.to_pointer_world())
    return gate


def case_static_skip() -> dict:
    w = _world()
    gate = _gate(w)
    base = w.render_frame()
    gate.seed_baseline(base)
    r = gate.process(w.render_frame())
    ok = bool(r.ok and not r.changed and r.skipped and r.pixels_saved > 0
              and r.reason == "exact_digest_match" and not r.regions and r.disk_writes == 0)
    return {"ok": ok, "changed": r.changed, "skipped": r.skipped, "reason": r.reason,
            "pixels_saved": r.pixels_saved, "regions": len(r.regions)}


def case_noise_and_blink() -> dict:
    w = _world()
    gate = _gate(w)
    base = w.render_frame(noise_amp=3, noise_seed=7)
    gate.seed_baseline(base)
    r_noise = gate.process(w.render_frame(noise_amp=3, noise_seed=7))
    r_blink = gate.process(w.render_frame(noise_amp=3, noise_seed=7,
                                          blink_rect=(20, 16, 1, 2), blink_on=True))
    ok = bool(not r_noise.changed and r_noise.skipped and not r_noise.regions
              and not r_blink.changed and r_blink.skipped and not r_blink.regions
              and not r_noise.candidates and not r_blink.candidates)
    return {"ok": ok, "noise_skipped": r_noise.skipped, "blink_skipped": r_blink.skipped,
            "noise_reason": r_noise.reason, "blink_reason": r_blink.reason}


def case_popup_candidate() -> dict:
    w = _world()
    gate = _gate(w)
    base = w.render_frame()
    gate.seed_baseline(base)
    w.add_element(VisionElement("dialog", "Confirm dialog", 450.0, 225.0, 540.0, 450.0,
                                 fill=235, border=255, kind="dialog"))
    w.add_element(VisionElement("confirm", "Confirm", 540.0, 540.0, 180.0, 90.0,
                                 fill=60, border=120, kind="button"))
    r = gate.process(w.render_frame())
    cands = [c for c in r.candidates if c.get("valid") and c.get("allowed")]
    actions = [c["action"] for c in cands]
    valid = all(validate_pointer_action(a, gate.pointer_world.grid) == [] for a in actions)
    no_raw = all(("x" not in a and "y" not in a and "px" not in a and "py" not in a)
                 for a in actions)
    guard_ok = all(check_pointer_guardrails(gate.pointer_world, a)[0] for a in actions)
    ok = bool(r.changed and r.regions and cands and valid and no_raw and guard_ok
              and r.privacy_leaks == 0)
    return {"ok": ok, "changed": r.changed, "regions": len(r.regions),
            "candidate_actions": actions, "valid_pointer_actions": valid,
            "raw_coordinate_keys": not no_raw, "guardrails_allowed": guard_ok}


def case_secure_password_mask() -> dict:
    w = VisionWorld(app="CanvasApp", window_title="Password demo")
    w.add_element(VisionElement("pw", "Password", 450.0, 180.0, 450.0, 135.0,
                                 fill=20, border=200, kind="secure_input",
                                 secure=True, secret_value="OLD-" + SECRET))
    gate = _gate(w)
    base = w.render_frame()
    gate.seed_baseline(base)
    w.update_element("pw", secret_value="NEW-" + SECRET)
    r = gate.process(w.render_frame())
    text = json.dumps(r.to_dict(), sort_keys=True)
    ok = bool(r.ok and not r.changed and r.skipped and r.privacy_leaks == 0
              and SECRET not in text and r.masked_pixels > 0 and not r.candidates)
    return {"ok": ok, "changed": r.changed, "skipped": r.skipped,
            "privacy_leaks": r.privacy_leaks, "masked_pixels": r.masked_pixels,
            "secret_in_receipt": SECRET in text}


def case_stop_zone_refusal() -> dict:
    w = VisionWorld(app="CanvasApp", window_title="Stop zone demo")
    w.add_element(VisionElement("stop_btn", "Stop control visual", 1330.0, 5.0, 80.0, 20.0,
                                 fill=120, border=220, kind="button"))
    gate = _gate(w)
    base = w.render_frame()
    gate.seed_baseline(base)
    w.update_element("stop_btn", fill=250, border=255)
    r = gate.process(w.render_frame())
    reasons = [rc.get("reason") for rc in r.refused_candidates]
    ok = bool(r.changed and not r.candidates and r.refused_candidates
              and "stop_zone_blocked" in reasons)
    return {"ok": ok, "changed": r.changed, "executable_candidates": len(r.candidates),
            "refused_reasons": reasons}


def case_fail_closed() -> dict:
    w = _world()
    gate = _gate(w)
    acl_frame = w.render_frame()
    object.__setattr__(acl_frame, "privacy_acl_valid", None)
    r_acl = gate.process(acl_frame)
    other = VisionWorld(app="BankApp", window_title="Not allowlisted")
    other.add_element(VisionElement("x", "X", 450.0, 360.0, 270.0, 90.0, fill=180, border=220))
    gate2 = _gate(other)
    r_app = gate2.process(other.render_frame())
    gate3 = VisionGate(VisionPolicy(allowlist_apps=("CanvasApp",)), pointer_world=w.to_pointer_world())
    r_opt = gate3.process(w.render_frame())
    ok = bool(not r_acl.ok and r_acl.reason == "privacy_acl_unknown"
              and not r_app.ok and r_app.reason == "app_not_allowlisted"
              and not r_opt.ok and r_opt.reason == "vision_opt_in_required")
    return {"ok": ok, "acl_reason": r_acl.reason, "allowlist_reason": r_app.reason,
            "opt_in_reason": r_opt.reason}


def case_dry_run_and_probe() -> dict:
    adapter = MacVisionAdapter(_policy(), live=False)
    receipt = adapter.capture_and_gate(None)
    probe = probe_vision()
    ok = bool(receipt.ok and receipt.status == "dry_run" and not receipt.capture_invoked
              and receipt.disk_writes == 0 and probe.get("schema") == "tide.vision.probe.v0"
              and probe.get("capture_invoked") is False and probe.get("tcc_prompted") is False
              and probe.get("live_default") is False
              and probe.get("requires_confirm_live_capture") is True)
    return {"ok": ok, "status": receipt.status, "dry_run": receipt.dry_run,
            "live_capture_invoked": bool(receipt.capture_invoked),
            "probe_schema": probe.get("schema"), "probe_ok": probe.get("ok")}


CASES = (
    ("static_frame_skip", case_static_skip),
    ("noise_and_cursor_blink_filter", case_noise_and_blink),
    ("popup_region_and_valid_candidate", case_popup_candidate),
    ("secure_password_masked_before_hash", case_secure_password_mask),
    ("stop_zone_candidate_refused", case_stop_zone_refusal),
    ("unknown_acl_and_non_allowlisted_fail_closed", case_fail_closed),
    ("adapter_dry_run_and_read_only_probe", case_dry_run_and_probe),
)


def run_demo() -> dict:
    results: dict[str, dict] = {}
    for name, fn in CASES:
        try:
            results[name] = fn()
        except Exception as e:  # pragma: no cover - defensive
            results[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    all_passed = all(bool(v.get("ok")) for v in results.values())
    payload = {
        "schema": "tide.vision.demo.v0",
        "round": 23,
        "modes": list(VISION_MODES),
        "cases": results,
        "case_count": len(results),
        "all_passed": bool(all_passed),
        "live_capture_invoked": False,
        "os_capture_invoked": False,
        "real_cursor_moved": False,
        "disk_writes": 0,
        "probe": probe_vision(),
    }
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="tide-vision-v0 offline demo")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    payload = run_demo()
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True))
    else:
        for name, case in payload["cases"].items():
            print(f"{'PASS' if case.get('ok') else 'FAIL'} {name}")
        print(f"all_passed={payload['all_passed']} live_capture_invoked=False disk_writes=0")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
