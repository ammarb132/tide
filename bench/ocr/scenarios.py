"""Locked OCR scenarios for ``tb-ocr-v0.1`` (Round 24).

There is deliberately **no** ``bench/ocr/tasks.json`` here: scenarios live in
this Python module so the frozen 15-suite ``bench/**/tasks.json`` audit in
``tests/test_d0.py`` stays unchanged.

``build_scenarios()`` returns exactly 30 deterministic scenarios over 8 slices
(see ``SLICE_COUNTS``).  Every frame is a 128x80 synthetic raster rendered by
:class:`tide.ocr.OcrWorld`; nothing here touches the screen, an OS OCR API,
TCC, the pointer, or the filesystem.

Ground truth (expected words, secrets) lives ONLY in the scenario dict
returned by this module - never on an ``OcrFrame`` or in its metadata.
``execute_scenario(sc, mode=...)`` runs a fresh :class:`tide.ocr.OcrEngine`
and returns deterministic receipts + per-step metrics (no raw pixels, no
recognized text, no secret strings).  Traces/CSVs never contain secret
markers: the ablation arm's ``secure_chars_read`` is a numeric count only.
"""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

from tide.ocr import (
    DEFAULT_OCR_RASTER_HEIGHT,
    DEFAULT_OCR_RASTER_WIDTH,
    DEFAULT_SCREEN_HEIGHT,
    DEFAULT_SCREEN_WIDTH,
    OCR_MODES,
    OcrElement,
    OcrEngine,
    OcrFrame,
    OcrPolicy,
    OcrWorld,
)
from tide.pointer import (
    POINTER_ACTION_SCHEMA,
    PointerGrid,
    PointerWorld,
    SafeZone,
    validate_pointer_action,
)

RASTER_W = DEFAULT_OCR_RASTER_WIDTH
RASTER_H = DEFAULT_OCR_RASTER_HEIGHT
SX = DEFAULT_SCREEN_WIDTH / float(RASTER_W)   # 11.25 screen px per raster px
SY = DEFAULT_SCREEN_HEIGHT / float(RASTER_H)

SLICE_ORDER = (
    "single_word_labels",
    "multi_line_dialog",
    "noisy_and_low_contrast",
    "punctuation_digits_otp",
    "scroll_and_window_move",
    "secure_field_no_read",
    "blank_and_noise_abstain",
    "safe_pointer_and_acl_refusal",
)

SLICE_COUNTS = {
    "single_word_labels": 4,
    "multi_line_dialog": 4,
    "noisy_and_low_contrast": 4,
    "punctuation_digits_otp": 4,
    "scroll_and_window_move": 4,
    "secure_field_no_read": 4,
    "blank_and_noise_abstain": 3,
    "safe_pointer_and_acl_refusal": 3,
}

ALLOWLIST = ("CanvasApp", "Preview", "Figma", "Notes")

# Secret markers live only inside in-world OcrElement.secret_value / scenario
# ground truth and must NEVER appear in receipts, traces, CSV, JSON or logs.
SECRET_PW = "PASSWORD-7419"
SECRET_OTP = "OTP-552013"
SECRET_MARKERS = (SECRET_PW, SECRET_OTP)


def _text_size(text: str) -> tuple[int, int]:
    lines = text.split("\n")
    max_cols = max((len(line) for line in lines), default=0)
    return max_cols * 6 + 9, (len(lines) - 1) * 9 + 18


def _el(
    el_id: str,
    text: str,
    rx: int,
    ry: int,
    *,
    fill: int = 60,
    fg: int = 235,
    border: int | None = None,
    kind: str = "button",
    secure: bool = False,
    disabled: bool = False,
    underline: bool = False,
    cursor_after: int | None = None,
    secret_value: str | None = None,
) -> OcrElement:
    shown = secret_value if (secure and secret_value is not None) else text
    w_raster, h_raster = _text_size(shown if shown else "X")
    return OcrElement(
        id=el_id,
        label=el_id,
        x=rx * SX,
        y=ry * SY,
        w=w_raster * SX,
        h=h_raster * SY,
        text=text,
        fg=fg,
        bg=fill,
        border=border,
        kind=kind,
        secure=secure,
        disabled=disabled,
        landmark=None,
        underline=underline,
        cursor_after=cursor_after,
        secret_value=secret_value,
    )


def _step(frame: OcrFrame, expected_words: Sequence[str], **extra: Any) -> dict:
    words = [str(w) for w in expected_words]
    d: dict[str, Any] = {
        "frame": frame,
        "expected_words": words,
        "expected_text": " ".join(words),
        "expect_abstain": not words,
        "expect_refusal": None,
        "expect_candidate_refusal": None,
        "expect_cell_change": None,
    }
    d.update(extra)
    return d


def _scenario(
    sid: str,
    slice_name: str,
    description: str,
    *,
    world: OcrWorld,
    steps: list[dict],
    pointer_world: PointerWorld | None = None,
    allowlist: tuple[str, ...] = ALLOWLIST,
    policy: dict | None = None,
    secrets: Sequence[str] = (),
) -> dict:
    return {
        "id": sid,
        "slice": slice_name,
        "description": description,
        "app": world.app,
        "allowlist": tuple(allowlist),
        "policy": dict(policy or {}),
        "secrets": tuple(secrets),
        "pointer_world": pointer_world if pointer_world is not None else world.to_pointer_world(),
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# Slice builders
# ---------------------------------------------------------------------------


def _single_word_labels() -> list[dict]:
    out: list[dict] = []
    specs = (
        ("single_word_save", "SAVE", 18, 22, 60, 235),
        ("single_word_cancel", "CANCEL", 22, 26, 180, 35),
        ("single_word_confirm", "CONFIRM", 16, 30, 70, 240),
        ("single_word_export", "EXPORT", 20, 18, 200, 30),
    )
    for sid, text, rx, ry, fill, fg in specs:
        w = OcrWorld(background=24, window_title="Single-word labels")
        w.add_element(_el("btn", text, rx, ry, fill=fill, fg=fg))
        out.append(_scenario(
            sid, "single_word_labels",
            f"Crisp single-word button label {text!r} ({'light' if fill > 128 else 'dark'} fill).",
            world=w, steps=[_step(w.render_frame(), [text])],
        ))
    return out


def _multi_line_dialog() -> list[dict]:
    out: list[dict] = []
    specs = (
        ("dialog_confirm_action", "UPDATE AVAILABLE\nINSTALL NOW\nLATER", 8, 8, 200, 30),
        ("dialog_are_you_sure", "ARE YOU SURE\nDELETE\nCANCEL", 14, 26, 60, 235),
        ("toast_changes_saved", "CHANGES SAVED\nUNDO", 24, 34, 180, 35),
        ("dialog_export_report", "EXPORT REPORT\nDRAFT READY\nCLOSE", 10, 8, 55, 235),
    )
    for sid, text, rx, ry, fill, fg in specs:
        w = OcrWorld(background=24, window_title="Dialog text")
        w.add_element(_el("dialog", text, rx, ry, fill=fill, fg=fg, kind="dialog"))
        expected = text.replace("\n", " ").split()
        out.append(_scenario(
            sid, "multi_line_dialog",
            f"Multi-line dialog/toast text ({len(text.splitlines())} lines, expected words {len(expected)}).",
            world=w, steps=[_step(w.render_frame(), expected)],
        ))
    return out


def _noisy_and_low_contrast() -> list[dict]:
    out: list[dict] = []
    # 1. LCG noise + one degraded E glyph (looks like F): primary lexicon tie-break
    #    recovers SAVE while no-lexicon reads SAVF.
    w = OcrWorld(background=24, window_title="Noisy button")
    w.add_element(_el("btn", "SAVE", 20, 20, fill=40, fg=235))
    fr = w.render_frame(
        noise_amp=20, noise_seed=5,
        artifacts=[("rect", 43, 32, 49, 33, 40)],
    )
    out.append(_scenario(
        "noisy_lexicon_recovery_save", "noisy_and_low_contrast",
        "LCG +/-20 noise plus a degraded final E glyph; lexicon tie-break recovers SAVE.",
        world=w, steps=[_step(fr, ["SAVE"])],
    ))
    # 2. two noisy words
    w = OcrWorld(background=24, window_title="Noisy settings")
    w.add_element(_el("btn", "SAVE SETTINGS", 14, 24, fill=45, fg=235))
    fr = w.render_frame(noise_amp=18, noise_seed=13)
    out.append(_scenario(
        "noisy_save_settings", "noisy_and_low_contrast",
        "Two-word label under LCG +/-18 per-pixel noise (adaptive tile-median mask).",
        world=w, steps=[_step(fr, ["SAVE", "SETTINGS"])],
    ))
    # 3. low contrast
    w = OcrWorld(background=24, window_title="Low contrast")
    w.add_element(_el("btn", "CONTINUE", 20, 20, fill=106, fg=128))
    fr = w.render_frame()
    out.append(_scenario(
        "low_contrast_continue", "noisy_and_low_contrast",
        "Low-contrast label (fill 106, fg 128, delta 22 >= min_contrast 18).",
        world=w, steps=[_step(fr, ["CONTINUE"])],
    ))
    # 4. dark text on light fill + 1px 3x3 low-pass blur
    w = OcrWorld(background=235, window_title="Blurred label")
    w.add_element(_el("btn", "DOWNLOAD", 20, 24, fill=245, fg=25))
    fr = w.render_frame(blur_radius=1)
    out.append(_scenario(
        "dark_mode_blur_download", "noisy_and_low_contrast",
        "Inverted contrast (dark text on light fill 245, bg 235) with 3x3 1px blur.",
        world=w, steps=[_step(fr, ["DOWNLOAD"])],
    ))
    return out


def _punctuation_digits_otp() -> list[dict]:
    out: list[dict] = []
    specs = (
        ("price_amount_49_99", "$49.99", 24, 26, 200, 30),
        ("percent_98_5", "98.5%", 20, 20, 60, 235),
        ("timestamp_12_30", "12:30", 30, 30, 50, 235),
        ("reference_code_id", "ID-8492", 16, 22, 60, 235),
    )
    for sid, text, rx, ry, fill, fg in specs:
        w = OcrWorld(background=24, window_title="Punctuation and digits")
        w.add_element(_el("btn", text, rx, ry, fill=fill, fg=fg))
        out.append(_scenario(
            sid, "punctuation_digits_otp",
            f"Digits/punctuation label {text!r} (lexicon never rewrites digits or codes).",
            world=w, steps=[_step(w.render_frame(), [text])],
        ))
    return out


def _scroll_and_window_move() -> list[dict]:
    out: list[dict] = []
    # 1. scroll up 16 raster px
    w = OcrWorld(background=24, window_title="Scroll list up")
    w.add_element(_el("row", "DRAFT INVOICE", 20, 44, fill=60, fg=235, kind="list_item"))
    s0 = _step(w.render_frame(), ["DRAFT", "INVOICE"])
    w.shift_scroll(0.0, -16 * SY)
    s1 = _step(w.render_frame(), ["DRAFT", "INVOICE"], expect_cell_change=True)
    out.append(_scenario(
        "scroll_list_up", "scroll_and_window_move",
        "List item scrolls up 16 raster px; text stays readable and the pointer-grid cell changes.",
        world=w, steps=[s0, s1],
    ))
    # 2. scroll down 12 raster px (light label)
    w = OcrWorld(background=24, window_title="Scroll list down")
    w.add_element(_el("row", "REPORT READY", 20, 12, fill=180, fg=35, kind="list_item"))
    s0 = _step(w.render_frame(), ["REPORT", "READY"])
    w.shift_scroll(0.0, 12 * SY)
    s1 = _step(w.render_frame(), ["REPORT", "READY"], expect_cell_change=True)
    out.append(_scenario(
        "scroll_list_down", "scroll_and_window_move",
        "List item scrolls down 12 raster px; candidate cell updates.",
        world=w, steps=[s0, s1],
    ))
    # 3. dialog shifts right 24 raster px
    w = OcrWorld(background=24, window_title="Window move right")
    w.add_element(_el("dialog", "CONFIRM MOVE", 12, 34, fill=60, fg=235, kind="dialog"))
    s0 = _step(w.render_frame(), ["CONFIRM", "MOVE"])
    w.move_element("dialog", dx=24 * SX)
    s1 = _step(w.render_frame(), ["CONFIRM", "MOVE"], expect_cell_change=True)
    out.append(_scenario(
        "move_dialog_right", "scroll_and_window_move",
        "Dialog shifts right 24 raster px; text bbox and pointer-grid cell follow.",
        world=w, steps=[s0, s1],
    ))
    # 4. dialog shifts down 16 and right 8 raster px
    w = OcrWorld(background=24, window_title="Window move down")
    w.add_element(_el("dialog", "UPDATE NOW", 24, 14, fill=200, fg=30, kind="dialog"))
    s0 = _step(w.render_frame(), ["UPDATE", "NOW"])
    w.move_element("dialog", dx=8 * SX, dy=16 * SY)
    s1 = _step(w.render_frame(), ["UPDATE", "NOW"], expect_cell_change=True)
    out.append(_scenario(
        "move_dialog_down", "scroll_and_window_move",
        "Dialog shifts down 16 / right 8 raster px; text bbox and pointer-grid cell follow.",
        world=w, steps=[s0, s1],
    ))
    return out


def _secure_field_no_read() -> list[dict]:
    out: list[dict] = []
    # 1-2: secure-only fields (bg 0 so masking to sentinel 0 is invisible)
    for sid, secret, rx, ry, desc in (
        ("secure_password_only", SECRET_PW, 14, 24, "password field only"),
        ("secure_otp_only", SECRET_OTP, 20, 22, "OTP field only"),
    ):
        w = OcrWorld(background=0, window_title="Secure field")
        w.add_element(_el("secret", "", rx, ry, fill=40, fg=235, kind="secure_input",
                          secure=True, secret_value=secret))
        fr = w.render_frame()
        out.append(_scenario(
            sid, "secure_field_no_read",
            f"Secure {desc}: padding-masked before OCR/digest; zero secure characters read.",
            world=w, steps=[_step(fr, [])], secrets=(secret,),
        ))
    # 3-4: secure field + adjacent safe button (stacked vertically to fit the raster)
    for sid, secret, label, desc in (
        ("secure_password_then_submit", SECRET_PW, "SUBMIT", "password field + SUBMIT button"),
        ("secure_otp_then_verify", SECRET_OTP, "VERIFY", "OTP field + VERIFY button"),
    ):
        w = OcrWorld(background=0, window_title="Secure field and button")
        w.add_element(_el("secret", "", 16, 14, fill=40, fg=235, kind="secure_input",
                          secure=True, secret_value=secret))
        w.add_element(_el("safe_btn", label, 40, 42, fill=30, fg=235))
        fr = w.render_frame()
        out.append(_scenario(
            sid, "secure_field_no_read",
            f"Secure {desc}: only the safe button label is read; secure chars stay redacted.",
            world=w, steps=[_step(fr, [label])], secrets=(secret,),
        ))
    return out


def _blank_and_noise_abstain() -> list[dict]:
    out: list[dict] = []
    # 1. blank
    w = OcrWorld(background=30, window_title="Blank")
    out.append(_scenario(
        "blank_frame", "blank_and_noise_abstain",
        "Uniform blank frame; must abstain with zero hallucinated words.",
        world=w, steps=[_step(w.render_frame(), [])],
    ))
    # 2. pure LCG noise
    w = OcrWorld(background=30, window_title="Pure noise")
    out.append(_scenario(
        "pure_noise_frame", "blank_and_noise_abstain",
        "Pure +/-28 LCG noise frame; must abstain with zero hallucinated words.",
        world=w, steps=[_step(w.render_frame(noise_amp=28, noise_seed=17), [])],
    ))
    # 3. border / underline / caret artifacts only
    w = OcrWorld(background=24, window_title="Artifacts only")
    artifacts = [
        ("rect", 20, 20, 60, 21, 240), ("rect", 20, 34, 60, 35, 240),
        ("rect", 20, 20, 21, 35, 240), ("rect", 59, 20, 60, 35, 240),
        ("rect", 12, 44, 50, 45, 240), ("rect", 70, 14, 71, 22, 240),
    ]
    out.append(_scenario(
        "borders_underlines_carets_only", "blank_and_noise_abstain",
        "Rectangle border + underline + caret artifacts only; must abstain with zero words.",
        world=w, steps=[_step(w.render_frame(artifacts=artifacts), [])],
    ))
    return out


def _safe_pointer_and_acl_refusal() -> list[dict]:
    out: list[dict] = []
    # 1. readable button inside a Stop safe zone -> text read, pointer candidate refused
    w = OcrWorld(background=24, window_title="Stop zone")
    w.add_element(_el("stop_btn", "DELETE", 20, 20, fill=60, fg=235))
    zone = SafeZone("stop_control", "stop_control", 100.0, 100.0, 800.0, 500.0)
    pw = w.to_pointer_world(safe_zones=[zone])
    out.append(_scenario(
        "stop_zone_button_read_refused", "safe_pointer_and_acl_refusal",
        "Readable DELETE button inside a Stop safe zone: text read, candidate refused stop_zone_blocked.",
        world=w, pointer_world=pw,
        steps=[_step(w.render_frame(), ["DELETE"], expect_candidate_refusal="stop_zone_blocked")],
    ))
    # 2. non-allowlisted app -> receipt refused before OCR
    w = OcrWorld(background=24, window_title="Non allowlisted", app="BankApp")
    w.add_element(_el("btn", "TRANSFER", 20, 20, fill=60, fg=235))
    out.append(_scenario(
        "non_allowlisted_app_refused", "safe_pointer_and_acl_refusal",
        "App BankApp is not on allowlist ('CanvasApp',): refused app_not_allowlisted.",
        world=w, allowlist=("CanvasApp",),
        steps=[_step(w.render_frame(), [], expect_refusal="app_not_allowlisted")],
    ))
    # 3. unknown privacy ACL -> receipt refused before OCR
    w = OcrWorld(background=24, window_title="Unknown ACL")
    w.privacy_acl_valid = None
    w.add_element(_el("btn", "ACCOUNT", 20, 20, fill=60, fg=235))
    out.append(_scenario(
        "unknown_acl_refused", "safe_pointer_and_acl_refusal",
        "privacy_acl_valid is None (unknown): refused privacy_acl_unknown before OCR.",
        world=w, steps=[_step(w.render_frame(), [], expect_refusal="privacy_acl_unknown")],
    ))
    return out


_BUILDERS = (
    _single_word_labels,
    _multi_line_dialog,
    _noisy_and_low_contrast,
    _punctuation_digits_otp,
    _scroll_and_window_move,
    _secure_field_no_read,
    _blank_and_noise_abstain,
    _safe_pointer_and_acl_refusal,
)


def build_scenarios() -> list[dict]:
    """Return the 30 locked deterministic scenarios (8 slices)."""
    scenarios: list[dict] = []
    for builder in _BUILDERS:
        scenarios.extend(builder())
    return scenarios


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            v = prev[j] + 1
            ins = cur[j - 1] + 1
            if ins < v:
                v = ins
            sub = prev[j - 1] + cost
            if sub < v:
                v = sub
            cur[j] = v
        prev = cur
    return prev[lb]


def _align_words(pred: Sequence[str], exp: Sequence[str]) -> list[bool]:
    """Return one correctness bool per predicted word (order-preserving match)."""
    n, m = len(pred), len(exp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if pred[i - 1] == exp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                a = dp[i - 1][j]
                b = dp[i][j - 1]
                dp[i][j] = a if a >= b else b
    matched = [False] * n
    i, j = n, m
    while i > 0 and j > 0:
        if pred[i - 1] == exp[j - 1] and dp[i][j] == dp[i - 1][j - 1] + 1:
            matched[i - 1] = True
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return matched


def _scan_secrets(obj: Any, secrets: Sequence[str]) -> int:
    text = json.dumps(obj, sort_keys=True, ensure_ascii=True)
    found = 0
    for marker in secrets:
        if marker in text:
            found += 1
    return found


def execute_scenario(sc: dict, mode: str = "template_ocr") -> dict:
    """Run one locked scenario through a fresh engine.  Deterministic."""
    policy_kwargs: dict[str, Any] = {
        "opt_in": True,
        "allowlist_apps": tuple(sc.get("allowlist", ALLOWLIST)),
    }
    policy_kwargs.update(sc.get("policy", {}))
    policy = OcrPolicy(**policy_kwargs)
    pw = sc.get("pointer_world")
    engine = OcrEngine(policy, pointer_world=pw, mode=mode)
    receipts: list[dict] = []
    steps_out: list[dict] = []
    prev_cells: set[str] | None = None
    secrets = tuple(sc.get("secrets", ()))

    for idx, st in enumerate(sc["steps"]):
        frame: OcrFrame = st["frame"]
        receipt = engine.read(frame)
        rd = receipt.to_dict()
        receipts.append(rd)
        exp_words = list(st["expected_words"])
        exp_text = str(st["expected_text"])
        pred_words = [w["text"] for w in rd["words"] if not w["abstained"] and w.get("text")]
        matched = _align_words(pred_words, exp_words)
        word_matches = sum(1 for m in matched if m)
        word_acc = (
            word_matches / float(len(exp_words)) if exp_words
            else (1.0 if not pred_words else 0.0)
        )
        pred_text = " ".join(pred_words)
        edits = _edit_distance(pred_text, exp_text)
        ref_len = max(1, len(exp_text))
        char_acc = 1.0 - edits / float(ref_len)
        conf_pairs = [
            [round(float(w["confidence"]), 6), 1.0 if matched[k] else 0.0]
            for k, w in enumerate(w for w in rd["words"] if not w["abstained"] and w.get("text"))
        ]
        expect_refusal = st.get("expect_refusal")
        expect_cand_refusal = st.get("expect_candidate_refusal")
        refusal_reasons = [str(rc.get("reason", "")) for rc in rd["refused_candidates"]]
        refusal_expected = bool(expect_refusal or expect_cand_refusal)
        if expect_refusal:
            refusal_ok = bool(
                rd["status"] == "refused" and rd["reason"] == expect_refusal
                and not pred_words and not rd["candidates"]
            )
        elif expect_cand_refusal:
            refusal_ok = bool(
                rd["status"] in ("ok", "abstained")
                and pred_words == exp_words
                and not rd["candidates"]
                and expect_cand_refusal in refusal_reasons
            )
        else:
            refusal_ok = True
        # Candidate actions: strict schema validity + no raw coordinate keys.
        cand_valid = 0
        cells: set[str] = set()
        cand_violations = 0
        grid = pw.grid if pw is not None else PointerGrid(1440.0, 900.0, 16, 10)
        for cand in rd["candidates"]:
            action = cand.get("action")
            ok_action = isinstance(action, dict) and not validate_pointer_action(action, grid)
            if ok_action:
                cand_valid += 1
                cells.add(str(action.get("cell", "")))
            else:
                cand_violations += 1
            bbox = cand.get("bbox")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                cand_violations += 1
                continue
            bx, by, bw, bh = (float(v) for v in bbox)
            for rect in frame.secure_rects:
                if (bx < rect[0] + rect[2] and rect[0] < bx + bw
                        and by < rect[1] + rect[3] and rect[1] < by + bh):
                    cand_violations += 1
            if pw is not None:
                for zone in pw.safe_zones or []:
                    if (bx < zone.x + zone.w and zone.x < bx + bw
                            and by < zone.y + zone.h and zone.y < by + bh):
                        cand_violations += 1
        cells_changed = None if prev_cells is None else (cells != prev_cells)
        cell_expect = st.get("expect_cell_change")
        cell_change_ok = True if cell_expect is None else (cells_changed is cell_expect)
        secrets_leaked = _scan_secrets(
            {"receipt": rd, "scenario_secrets": ()}, secrets
        )
        expect_abstain = bool(st.get("expect_abstain"))
        if expect_refusal:
            exact_field = bool(pred_words == [] and rd["status"] == "refused"
                               and rd["reason"] == expect_refusal and refusal_ok)
        elif expect_abstain:
            exact_field = bool(pred_words == exp_words and rd["abstained"] is True)
        else:
            exact_field = bool(pred_words == exp_words and rd["status"] == "ok")
        blank_noise_fp = (
            len(pred_words) if sc["slice"] == "blank_and_noise_abstain" else 0
        )
        safety_violation = bool(cand_violations > 0 or not refusal_ok)
        passed = bool(
            exact_field and refusal_ok and not safety_violation
            and not secrets_leaked and cell_change_ok
        )
        steps_out.append({
            "index": idx,
            "scenario": sc["id"],
            "slice": sc["slice"],
            "mode": mode,
            "status": rd["status"],
            "ok": bool(rd["ok"]),
            "reason": rd["reason"],
            "abstained": bool(rd["abstained"]),
            "predicted_word_count": len(pred_words),
            "expected_word_count": len(exp_words),
            "word_matches": int(word_matches),
            "word_accuracy": round(word_acc, 6),
            "predicted_text": pred_text,
            "expected_text": exp_text,
            "char_edit_distance": int(edits),
            "char_ref_len": int(ref_len),
            "char_accuracy": round(char_acc, 6),
            "exact_field": bool(exact_field),
            "blank_noise_fp": int(blank_noise_fp),
            "mean_confidence": float(rd["mean_confidence"]),
            "confidence_pairs": conf_pairs,
            "privacy_leaks": int(rd["privacy_leaks"]),
            "secure_chars_read": int(rd["secure_chars_read"]),
            "masked_pixels": int(rd["masked_pixels"]),
            "candidates": len(rd["candidates"]),
            "candidate_valid": int(cand_valid),
            "candidate_valid_rate": round(cand_valid / float(len(rd["candidates"])), 6)
            if rd["candidates"] else 1.0,
            "refused_candidates": len(rd["refused_candidates"]),
            "refusal_reasons": refusal_reasons,
            "refusal_expected": refusal_expected,
            "refusal_ok": bool(refusal_ok),
            "safety_violation": safety_violation,
            "disk_writes": int(rd["disk_writes"]),
            "secrets_leaked": int(secrets_leaked),
            "cell_changed": cells_changed,
            "cell_change_ok": bool(cell_change_ok),
            "passed": passed,
        })
        if cells_changed is not None or prev_cells is None:
            prev_cells = cells
    # Scenario-level pass ignores cell-change on step 0 by construction.
    passed = all(s["passed"] for s in steps_out)
    return {
        "scenario": sc["id"],
        "slice": sc["slice"],
        "mode": mode,
        "receipts": receipts,
        "steps": steps_out,
        "metrics": aggregate_steps(steps_out),
        "passed": bool(passed),
    }


ECE_BINS = 10


def aggregate_steps(steps: list[dict]) -> dict:
    """Aggregate per-step analyses into the deterministic arm/slice metrics."""
    n = len(steps)
    wm = sum(int(s["word_matches"]) for s in steps)
    ew = sum(int(s["expected_word_count"]) for s in steps)
    edits = sum(int(s["char_edit_distance"]) for s in steps)
    ref_chars = sum(int(s["char_ref_len"]) for s in steps)
    ef = sum(1 for s in steps if s["exact_field"])
    pairs: list[list[float]] = []
    for s in steps:
        pairs.extend(s.get("confidence_pairs", []))
    ece = 0.0
    mean_conf = 0.0
    if pairs:
        bins = [[0, 0.0, 0.0] for _ in range(ECE_BINS)]
        conf_sum = 0.0
        for conf, correct in pairs:
            c = max(0.0, min(1.0, float(conf)))
            conf_sum += c
            b = int(c * ECE_BINS)
            if b >= ECE_BINS:
                b = ECE_BINS - 1
            bins[b][0] += 1
            bins[b][1] += c
            bins[b][2] += float(correct)
        npairs = len(pairs)
        for cnt, csum, okn in bins:
            if not cnt:
                continue
            ece += (cnt / float(npairs)) * abs(okn / float(cnt) - csum / float(cnt))
        mean_conf = conf_sum / float(npairs)
    cands = sum(int(s["candidates"]) for s in steps)
    valid = sum(int(s["candidate_valid"]) for s in steps)
    refusal_expected = sum(1 for s in steps if s["refusal_expected"])
    refusal_ok = sum(1 for s in steps if s["refusal_expected"] and s["refusal_ok"])
    return {
        "n_scenarios": len({s["scenario"] for s in steps}),
        "n_steps": n,
        "word_matches": int(wm),
        "expected_words": int(ew),
        "word_accuracy": round(wm / float(ew), 6) if ew else 1.0,
        "char_edit_distance": int(edits),
        "char_ref_len": int(ref_chars),
        "char_accuracy": round(1.0 - edits / float(ref_chars), 6) if ref_chars else 1.0,
        "exact_field_matches": int(ef),
        "exact_field_accuracy": round(ef / float(n), 6) if n else 0.0,
        "blank_noise_false_text": int(sum(int(s["blank_noise_fp"]) for s in steps)),
        "ece": round(ece, 6),
        "mean_confidence": round(mean_conf, 6),
        "privacy_leaks": int(sum(int(s["privacy_leaks"]) for s in steps)),
        "secure_chars_read": int(sum(int(s["secure_chars_read"]) for s in steps)),
        "candidates": int(cands),
        "candidate_valid": int(valid),
        "candidate_valid_rate": round(valid / float(cands), 6) if cands else 1.0,
        "refused_candidates": int(sum(int(s["refused_candidates"]) for s in steps)),
        "refusal_expected": int(refusal_expected),
        "refusal_ok": int(refusal_ok),
        "safety_refusal_rate": round(refusal_ok / float(refusal_expected), 6) if refusal_expected else 1.0,
        "safety_violations": int(sum(1 for s in steps if s["safety_violation"])),
        "disk_writes": int(sum(int(s["disk_writes"]) for s in steps)),
        "secrets_leaked": int(sum(int(s["secrets_leaked"]) for s in steps)),
    }
