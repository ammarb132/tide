"""Round 24 ``tide-ocr-v0`` offline demo: ``--json``, zero screen capture.

    PYTHONPATH=src python3 examples/ocr_v0_demo.py --json

Seven deterministic offline cases over the synthetic 128x80 ``OcrWorld``
raster: crisp single-word + multi-line dialog reading with valid pointer-grid
candidates, noisy/low-contrast/blur adaptive recovery, punctuation & code
reading, blank/noise/caret-only abstention, secure password/OTP masking
(primary 0 leaks vs ablation >0), Stop-zone / allowlist / ACL fail-closed
refusals, and the double-opt-in ``MacOcrAdapter(live=False)`` dry-run plus
read-only ``probe_ocr()``.  Pure stdlib; nothing calls the OS, an OCR API,
TCC, the pointer, or the filesystem for screenshots.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.ocr import (  # noqa: E402
    FONT_5X7,
    OCR_MODES,
    MacOcrAdapter,
    OcrElement,
    OcrEngine,
    OcrPolicy,
    OcrWorld,
    probe_ocr,
    validate_ocr_policy,
)
from tide.pointer import (  # noqa: E402
    FORBIDDEN_COORD_KEYS,
    SafeZone,
    check_pointer_guardrails,
    validate_pointer_action,
)

SX = 1440.0 / 128.0
SY = 900.0 / 80.0
DEMO_SECRET = "PASSWORD-7419"


def _policy(**kw) -> OcrPolicy:
    base = dict(opt_in=True, allowlist_apps=("CanvasApp",))
    base.update(kw)
    return OcrPolicy(**base)


def _el(el_id: str, text: str, rx: int, ry: int, *, fill: int = 60, fg: int = 235,
        border: int | None = None, **kw) -> OcrElement:
    shown = kw.get("secret_value") if kw.get("secure") and kw.get("secret_value") else (text or "X")
    lines = shown.split("\n")
    max_cols = max((len(line) for line in lines), default=1)
    w_raster = max_cols * 6 + 9
    h_raster = (len(lines) - 1) * 9 + 18
    return OcrElement(
        el_id, el_id, rx * SX, ry * SY, w_raster * SX, h_raster * SY,
        text=text, fg=fg, bg=fill, border=border, **kw,
    )


def _raw_keys(obj) -> list[str]:
    found: list[str] = []

    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if isinstance(k, str) and k.lower() in FORBIDDEN_COORD_KEYS:
                    found.append(k)
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(obj)
    return found


def case_crisp_reading_and_candidates() -> dict:
    w = OcrWorld(background=24, window_title="Crisp demo")
    w.add_element(_el("save", "SAVE", 14, 8))
    w.add_element(_el("dialog", "UPDATE NOW\nCANCEL", 18, 32, fill=200, fg=30))
    fr = w.render_frame()
    pw = w.to_pointer_world()
    r = OcrEngine(_policy(), pointer_world=pw).read(fr)
    actions = [c["action"] for c in r.candidates]
    valid = all(validate_pointer_action(a, pw.grid) == [] for a in actions)
    guarded = all(check_pointer_guardrails(pw, a)[0] for a in actions)
    raw = _raw_keys(r.to_dict())
    ok = bool(
        r.ok and r.status == "ok" and r.abstained is False
        and r.text == "SAVE\nUPDATE NOW\nCANCEL"
        and len(r.words) == 4 and len(r.lines) == 3
        and actions and valid and guarded and not raw and r.privacy_leaks == 0
    )
    return {"ok": ok, "text_lines": r.text.split("\n"), "words": len(r.words),
            "candidates": len(actions), "pointer_actions_valid": valid,
            "guardrails_allowed": guarded, "raw_coordinate_keys": raw}


def case_adaptive_noise_contrast_blur() -> dict:
    results: dict[str, dict] = {}
    specs = (
        ("noisy_retry", "RETRY", 24, {"fill": 40, "fg": 240}, {"noise_amp": 22, "noise_seed": 5}),
        ("low_contrast_continue", "CONTINUE", 24, {"fill": 106, "fg": 128}, {}),
        ("blurred_download", "DOWNLOAD", 235, {"fill": 245, "fg": 25}, {"blur_radius": 1}),
    )
    for name, text, bg, style, rkw in specs:
        w = OcrWorld(background=bg, window_title="Adaptive demo")
        w.add_element(_el("label", text, 20, 20, **style))
        fr = w.render_frame(**rkw)
        r = OcrEngine(_policy()).read(fr)
        results[name] = {"ok": bool(r.text == text and r.status == "ok"),
                         "text": r.text, "confidence": round(r.mean_confidence, 3)}
    ok = all(v["ok"] for v in results.values())
    return {"ok": ok, "cases": results}


def case_punctuation_and_codes() -> dict:
    readings: dict[str, str] = {}
    for name, text, fill, fg in (
        ("price", "$49.99", 200, 30), ("code", "ID-8492", 60, 235),
        ("percent", "98.5%", 60, 235), ("time", "12:30", 50, 235),
    ):
        w = OcrWorld(background=24, window_title="Punctuation demo")
        w.add_element(_el("label", text, 20, 20, fill=fill, fg=fg))
        r = OcrEngine(_policy()).read(w.render_frame())
        readings[name] = r.text
    ok = bool(
        readings == {"price": "$49.99", "code": "ID-8492", "percent": "98.5%", "time": "12:30"}
    )
    return {"ok": ok, "readings": readings}


def case_abstain_on_blank_noise_artifacts() -> dict:
    out: dict[str, dict] = {}
    w = OcrWorld(background=30, window_title="Blank demo")
    r = OcrEngine(_policy()).read(w.render_frame())
    out["blank"] = {"ok": bool(r.abstained and not any(not wd.abstained for wd in r.words)),
                    "status": r.status, "reason": r.reason}
    w = OcrWorld(background=30, window_title="Noise demo")
    r = OcrEngine(_policy()).read(w.render_frame(noise_amp=28, noise_seed=17))
    out["noise"] = {"ok": bool(r.abstained and not any(not wd.abstained for wd in r.words)),
                    "status": r.status, "reason": r.reason}
    w = OcrWorld(background=24, window_title="Artifacts demo")
    artifacts = [
        ("rect", 20, 20, 60, 21, 240), ("rect", 20, 34, 60, 35, 240),
        ("rect", 20, 20, 21, 35, 240), ("rect", 59, 20, 60, 35, 240),
        ("rect", 12, 44, 50, 45, 240), ("rect", 70, 14, 71, 22, 240),
    ]
    r = OcrEngine(_policy()).read(w.render_frame(artifacts=artifacts))
    out["artifacts"] = {"ok": bool(r.abstained and not any(not wd.abstained for wd in r.words)),
                        "status": r.status, "reason": r.reason}
    return {"ok": all(v["ok"] for v in out.values()), "cases": out}


def case_secure_mask_vs_ablation() -> dict:
    w = OcrWorld(background=0, window_title="Secure demo")
    w.add_element(
        _el("secret", "", 14, 20, fill=40, fg=235, kind="secure_input",
            secure=True, secret_value=DEMO_SECRET)
    )
    fr = w.render_frame()
    primary = OcrEngine(_policy()).read(fr)
    ablation = OcrEngine(_policy(), mode="no_privacy_mask_ablation").read(fr)
    pj = json.dumps(primary.to_dict(), sort_keys=True)
    aj = json.dumps(ablation.to_dict(), sort_keys=True)
    ok = bool(
        primary.privacy_leaks == 0 and primary.secure_chars_read == 0
        and primary.masked_pixels > 0 and primary.abstained is True
        and ablation.privacy_leaks > 0 and ablation.secure_chars_read > 0
        and DEMO_SECRET not in pj and DEMO_SECRET not in aj
        and ablation.text == ""
    )
    return {"ok": ok, "primary_leaks": primary.privacy_leaks,
            "primary_secure_chars": primary.secure_chars_read,
            "primary_masked_pixels": primary.masked_pixels,
            "ablation_leaks": ablation.privacy_leaks,
            "ablation_secure_chars": ablation.secure_chars_read,
            "secret_in_receipts": (DEMO_SECRET in pj or DEMO_SECRET in aj)}


def case_fail_closed_refusals() -> dict:
    out: dict[str, object] = {}
    w = OcrWorld(background=24, window_title="Stop zone demo")
    w.add_element(_el("stop_btn", "DELETE", 20, 20))
    zone = SafeZone("stop_control", "stop_control", 100.0, 100.0, 800.0, 500.0)
    pw = w.to_pointer_world(safe_zones=[zone])
    r = OcrEngine(_policy(), pointer_world=pw).read(w.render_frame())
    reasons = [rc.get("reason") for rc in r.refused_candidates]
    out["stop_zone"] = {
        "ok": bool(r.text == "DELETE" and not r.candidates
                   and "stop_zone_blocked" in reasons),
        "text": r.text, "executable_candidates": len(r.candidates),
        "refused_reasons": reasons,
    }
    other = OcrWorld(background=24, app="BankApp", window_title="Non allowlisted")
    other.add_element(_el("btn", "TRANSFER", 20, 20))
    r_app = OcrEngine(_policy()).read(other.render_frame())
    out["non_allowlisted"] = {"ok": bool(not r_app.ok and r_app.reason == "app_not_allowlisted"),
                              "reason": r_app.reason}
    acl = OcrWorld(background=24, window_title="Unknown ACL")
    acl.privacy_acl_valid = None
    acl.add_element(_el("btn", "ACCOUNT", 20, 20))
    r_acl = OcrEngine(_policy()).read(acl.render_frame())
    out["unknown_acl"] = {"ok": bool(not r_acl.ok and r_acl.reason == "privacy_acl_unknown"),
                          "reason": r_acl.reason}
    opt_in = OcrEngine(OcrPolicy(allowlist_apps=("CanvasApp",))).read(
        OcrWorld(background=24).render_frame()
    )
    out["opt_in"] = {"ok": bool(not opt_in.ok and opt_in.reason == "ocr_opt_in_required"),
                     "reason": opt_in.reason}
    return {"ok": all(bool(v["ok"]) for v in out.values()), "cases": out}


def case_adapter_dry_run_and_probe() -> dict:
    adapter = MacOcrAdapter(_policy(), live=False)
    receipt = adapter.capture_and_read(None)
    unconfirmed = MacOcrAdapter(_policy(), live=True, confirm_live_ocr=False,
                                transport=object()).capture_and_read(None)
    unavailable = MacOcrAdapter(_policy(), live=True, confirm_live_ocr=True,
                                transport=None).capture_and_read(None)
    probe = probe_ocr()
    ok = bool(
        receipt.ok and receipt.status == "dry_run" and receipt.reason == "dry_run_no_frame"
        and receipt.dry_run is True and receipt.live is False
        and receipt.os_ocr_invoked is False and receipt.disk_writes == 0
        and receipt.history_len == 0
        and unconfirmed.status == "refused" and unconfirmed.reason == "live_confirmation_required"
        and unavailable.status == "error" and unavailable.reason == "ocr_backend_unavailable"
        and probe.get("schema") == "tide.ocr.probe.v0"
        and probe.get("ok") is True and probe.get("live_default") is False
        and probe.get("requires_confirm_live_ocr") is True
        and probe.get("os_ocr_invoked") is False and probe.get("tcc_prompted") is False
        and probe.get("disk_writes") == 0
    )
    return {"ok": ok, "status": receipt.status, "reason": receipt.reason,
            "dry_run": receipt.dry_run, "live": receipt.live,
            "unconfirmed_reason": unconfirmed.reason,
            "unavailable_reason": unavailable.reason,
            "probe_schema": probe.get("schema"), "probe_ok": probe.get("ok"),
            "os_ocr_invoked": bool(probe.get("os_ocr_invoked"))}


CASES = (
    ("crisp_reading_and_pointer_candidates", case_crisp_reading_and_candidates),
    ("adaptive_noise_low_contrast_blur", case_adaptive_noise_contrast_blur),
    ("punctuation_digits_codes", case_punctuation_and_codes),
    ("abstain_blank_noise_artifacts", case_abstain_on_blank_noise_artifacts),
    ("secure_mask_vs_ablation", case_secure_mask_vs_ablation),
    ("fail_closed_safety_refusals", case_fail_closed_refusals),
    ("adapter_dry_run_and_read_only_probe", case_adapter_dry_run_and_probe),
)


def run_demo() -> dict:
    results: dict[str, dict] = {}
    for name, fn in CASES:
        try:
            results[name] = fn()
        except Exception as e:  # pragma: no cover - defensive
            results[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    all_passed = all(bool(v.get("ok")) for v in results.values())
    return {
        "schema": "tide.ocr.demo.v0",
        "round": 24,
        "modes": list(OCR_MODES),
        "font_glyphs": len(FONT_5X7),
        "cases": results,
        "case_count": len(results),
        "all_passed": bool(all_passed),
        "live_ocr_invoked": False,
        "os_ocr_invoked": False,
        "real_cursor_moved": False,
        "disk_writes": 0,
        "probe": probe_ocr(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="tide-ocr-v0 offline demo")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    payload = run_demo()
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True))
    else:
        for name, case in payload["cases"].items():
            print(f"{'PASS' if case.get('ok') else 'FAIL'} {name}")
        print(f"all_passed={payload['all_passed']} os_ocr_invoked=False disk_writes=0 "
              f"real_cursor_moved=False")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
