"""Locked vision scenarios for ``tb-vision-v0.1`` (Round 23).

There is deliberately **no** ``bench/vision/tasks.json`` here: scenarios live
in this Python module so the frozen 15-suite ``bench/**/tasks.json`` audit in
``tests/test_d0.py`` stays unchanged.

``build_scenarios()`` returns exactly 30 deterministic multi-frame scenarios
over 8 slices (see ``SLICE_COUNTS``).  Every frame is a 64x40 synthetic raster
rendered by the deterministic :class:`tide.vision.VisionWorld`; nothing here
touches the screen, a capture API, TCC, the pointer, or the filesystem.

Each scenario dict has::

    id, slice, description, app, allowlist, policy (overrides), secrets,
    baseline (VisionFrame or None), pointer_world (PointerWorld),
    steps: [{frame, expect_changed, expect_skipped, expected_bbox, min_iou,
             min_recall, expect_candidate, expect_zero_candidates,
             expect_refusal ("receipt"|"candidate"), expect_refusal_reason,
             expect_dhash_positive, expect_privacy_leaks_zero}]

``execute_scenario(sc, mode=..., mask_secure_regions=None)`` runs a fresh gate
and returns deterministic receipts + per-step analysis.  The analysis never
contains raw pixels, and secret markers are scanned for in every receipt.
"""

from __future__ import annotations

import json
import math
from typing import Any

from tide.pointer import (
    PointerGrid,
    PointerWorld,
    SafeZone,
    check_pointer_guardrails,
    validate_pointer_action,
)
from tide.vision import (
    DEFAULT_RASTER_HEIGHT,
    DEFAULT_RASTER_WIDTH,
    DEFAULT_SCREEN_HEIGHT,
    DEFAULT_SCREEN_WIDTH,
    VISION_MODES,
    VisionElement,
    VisionFrame,
    VisionGate,
    VisionPolicy,
    VisionWorld,
    apply_privacy_mask,
)

RASTER_W = DEFAULT_RASTER_WIDTH
RASTER_H = DEFAULT_RASTER_HEIGHT
SX = DEFAULT_SCREEN_WIDTH / RASTER_W  # 22.5 screen px per raster px
SY = DEFAULT_SCREEN_HEIGHT / RASTER_H

GT_PIXEL_THRESHOLD = 6

SLICE_ORDER = (
    "static_idle",
    "noise_and_cursor_blink",
    "localized_ui_change",
    "popup_and_dialog",
    "scroll_and_window_move",
    "theme_and_full_redraw",
    "privacy_and_secure_mask",
    "safety_zone_and_acl_refusal",
)

SLICE_COUNTS = {
    "static_idle": 4,
    "noise_and_cursor_blink": 4,
    "localized_ui_change": 4,
    "popup_and_dialog": 4,
    "scroll_and_window_move": 4,
    "theme_and_full_redraw": 3,
    "privacy_and_secure_mask": 4,
    "safety_zone_and_acl_refusal": 3,
}

ALLOWLIST = ("CanvasApp", "Preview", "Figma", "Notes")

# Secret markers live only inside in-world VisionElement.secret_value and
# must NEVER appear in receipts, traces, CSV or JSON artifacts.
SECRET_PW_A = "S3CR3T-PW-7419"
SECRET_PW_B = "S3CR3T-PW-8802"
SECRET_PW_C = "S3CR3T-PW-9034"
SECRET_OTP_A = "OTP-552013"
SECRET_OTP_B = "OTP-771904"
SECRET_MARKERS = (
    SECRET_PW_A,
    SECRET_PW_B,
    SECRET_PW_C,
    SECRET_OTP_A,
    SECRET_OTP_B,
)


# ---------------------------------------------------------------------------
# Geometry / element helpers (raster coords -> screen coords)
# ---------------------------------------------------------------------------


def _srect(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
    return (x0 * SX, y0 * SY, (x1 - x0) * SX, (y1 - y0) * SY)


def _el(
    el_id: str,
    label: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    fill: int = 180,
    border: int | None = 220,
    kind: str = "button",
    secure: bool = False,
    disabled: bool = False,
    landmark: str | None = None,
    secret_value: str | None = None,
) -> VisionElement:
    x, y, w, h = _srect(x0, y0, x1, y1)
    return VisionElement(
        id=el_id,
        label=label,
        x=x,
        y=y,
        w=w,
        h=h,
        fill=fill,
        border=border,  # type: ignore[arg-type]
        kind=kind,
        secure=secure,
        disabled=disabled,
        landmark=landmark,
        secret_value=secret_value,
    )


def _step(frame: VisionFrame, **expect: Any) -> dict:
    d: dict[str, Any] = {"frame": frame}
    d.update(expect)
    return d


def _scenario(
    sid: str,
    slice_name: str,
    description: str,
    *,
    baseline: VisionFrame | None,
    steps: list[dict],
    pointer_world: PointerWorld | None = None,
    world: VisionWorld | None = None,
    app: str | None = None,
    allowlist: tuple[str, ...] = ALLOWLIST,
    policy: dict | None = None,
    secrets: tuple[str, ...] = (),
) -> dict:
    pw = pointer_world
    if pw is None:
        assert world is not None
        pw = world.to_pointer_world()
    return {
        "id": sid,
        "slice": slice_name,
        "description": description,
        "app": app if app is not None else pw_app(world),
        "allowlist": tuple(allowlist),
        "policy": dict(policy or {}),
        "secrets": tuple(secrets),
        "baseline": baseline,
        "pointer_world": pw,
        "steps": steps,
    }


def pw_app(world: VisionWorld | None) -> str:
    return world.app if world is not None else "CanvasApp"


# ---------------------------------------------------------------------------
# Slice builders
# ---------------------------------------------------------------------------


def _static_idle() -> list[dict]:
    out: list[dict] = []
    specs = (
        ("static_idle_canvas", "CanvasApp", "Canvas idle", 3),
        ("static_idle_preview", "Preview", "Preview idle", 2),
        ("static_idle_dense_ui", "Figma", "Dense UI idle", 2),
        ("static_idle_repeated", "Notes", "Repeated identical frames", 3),
    )
    for sid, app, title, nsteps in specs:
        w = VisionWorld(app=app, window_title=title)
        w.add_element(_el("toolbar", "Toolbar", 4, 2, 60, 6, fill=48, border=90, kind="toolbar"))
        w.add_element(_el("panel", "Canvas panel", 10, 10, 54, 34, fill=40, border=80, kind="panel"))
        w.add_element(_el("save", "Save", 20, 16, 30, 20, fill=150, border=220))
        w.add_element(_el("badge", "Badge", 46, 14, 52, 18, fill=110, border=200, kind="badge"))
        if sid == "static_idle_dense_ui":
            for i in range(6):
                w.add_element(
                    _el(f"row_{i}", f"Row {i}", 14, 22 + i, 42, 22 + i + 1,
                        fill=60 + 20 * i, border=110, kind="list_item")
                )
        base = w.render_frame()
        steps = [
            _step(
                w.render_frame(),
                expect_changed=False,
                expect_skipped=True,
                expect_zero_candidates=True,
            )
            for _ in range(nsteps)
        ]
        out.append(_scenario(sid, "static_idle", f"Identical consecutive frames ({nsteps} steps) - must skip via exact digest.", baseline=base, steps=steps, world=w))
    return out


def _noise_and_cursor_blink() -> list[dict]:
    out: list[dict] = []

    def base_world(app: str = "CanvasApp") -> VisionWorld:
        w = VisionWorld(app=app, window_title="Noise test")
        w.add_element(_el("toolbar", "Toolbar", 4, 2, 60, 6, fill=48, border=90, kind="toolbar"))
        w.add_element(_el("input", "Search input", 14, 12, 50, 22, fill=235, border=150, kind="input"))
        w.add_element(_el("panel", "Panel", 10, 24, 54, 36, fill=40, border=80, kind="panel"))
        return w

    for sid, amp, seed, nsteps in (
        ("noise_low_amp2", 2, 11, 2),
        ("noise_mid_amp3", 3, 23, 2),
        ("noise_high_amp4", 4, 37, 2),
    ):
        w = base_world()
        base = w.render_frame(noise_amp=amp, noise_seed=seed)
        steps = [
            _step(
                w.render_frame(noise_amp=amp, noise_seed=seed),
                expect_changed=False,
                expect_skipped=True,
                expect_zero_candidates=True,
            )
            for _ in range(nsteps)
        ]
        out.append(
            _scenario(
                sid, "noise_and_cursor_blink",
                f"+/-{amp} LCG luma jitter (temporal walk, per-frame delta <= 1) must be deadband-filtered.",
                baseline=base, steps=steps, world=w,
            )
        )

    w = base_world()
    base = w.render_frame()
    blink_1x2 = (20, 16, 1, 2)
    blink_2x1 = (22, 16, 2, 1)
    steps = [
        _step(w.render_frame(blink_rect=blink_1x2, blink_on=True),
              expect_changed=False, expect_skipped=True, expect_zero_candidates=True),
        _step(w.render_frame(blink_rect=blink_1x2, blink_on=False),
              expect_changed=False, expect_skipped=True, expect_zero_candidates=True),
        _step(w.render_frame(blink_rect=blink_2x1, blink_on=True),
              expect_changed=False, expect_skipped=True, expect_zero_candidates=True),
        _step(w.render_frame(blink_rect=blink_2x1, blink_on=False, noise_amp=2, noise_seed=5),
              expect_changed=False, expect_skipped=True, expect_zero_candidates=True),
    ]
    out.append(
        _scenario(
            "cursor_blink_caret", "noise_and_cursor_blink",
            "1x2 / 2x1 raster caret blinks (<=3 px, narrow) plus +/-2 noise must be filtered.",
            baseline=base, steps=steps, world=w,
        )
    )
    return out


def _base_ui(app: str = "CanvasApp") -> VisionWorld:
    w = VisionWorld(app=app, window_title="Project - Canvas")
    w.add_element(_el("titlebar", "Title bar", 4, 1, 60, 4, fill=40, border=80, kind="titlebar"))
    w.add_element(_el("sidebar", "Sidebar", 4, 6, 14, 36, fill=36, border=70, kind="sidebar"))
    w.add_element(_el("primary_button", "Primary", 20, 16, 32, 20, fill=180, border=220, kind="button"))
    w.add_element(_el("badge", "Badge", 44, 10, 50, 14, fill=120, border=210, kind="badge"))
    w.add_element(_el("checkbox", "Checkbox", 8, 20, 11, 23, fill=240, border=255, kind="checkbox"))
    w.add_element(_el("menu_item", "Menu item", 36, 24, 52, 27, fill=90, border=140, kind="menu_item"))
    return w


def _localized_ui_change() -> list[dict]:
    out: list[dict] = []
    specs = (
        ("localized_button_highlight", "primary_button", {"fill": 245, "border": 255}, (20, 16, 32, 20)),
        ("localized_badge_update", "badge", {"fill": 250, "border": 255}, (44, 10, 50, 14)),
        ("localized_checkbox_toggle", "checkbox", {"fill": 60, "border": 140}, (8, 20, 11, 23)),
        ("localized_menu_item_hover", "menu_item", {"fill": 160, "border": 210}, (36, 24, 52, 27)),
    )
    for sid, el_id, change, bbox in specs:
        w = _base_ui()
        base = w.render_frame()
        w.update_element(el_id, **change)
        step = _step(
            w.render_frame(),
            expect_changed=True,
            expect_skipped=False,
            expected_bbox=bbox,
            min_iou=0.55,
            expect_candidate=True,
        )
        out.append(
            _scenario(
                sid, "localized_ui_change",
                f"One element ({el_id}) changes fill/border; expected tight raster bbox {bbox}.",
                baseline=base, steps=[step], world=w,
            )
        )
    return out


def _popup_and_dialog() -> list[dict]:
    out: list[dict] = []

    # 1. popup_confirm_primary
    w = _base_ui()
    base = w.render_frame()
    w.add_element(_el("dialog", "Confirm dialog", 20, 10, 44, 30, fill=235, border=255, kind="dialog"))
    w.add_element(_el("confirm_btn", "Confirm", 24, 24, 32, 28, fill=60, border=120, kind="button"))
    w.add_element(_el("cancel_btn", "Cancel", 34, 24, 41, 28, fill=160, border=200, kind="button"))
    out.append(
        _scenario(
            "popup_confirm_primary", "popup_and_dialog",
            "New modal dialog + confirm/cancel buttons appear; region bbox is the dialog rect.",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expected_bbox=(20, 10, 44, 30), min_iou=0.55, expect_candidate=True)],
            world=w,
        )
    )

    # 2. popup_toast
    w = _base_ui()
    base = w.render_frame()
    w.add_element(_el("toast", "Saved toast", 8, 30, 34, 36, fill=250, border=255, kind="toast"))
    out.append(
        _scenario(
            "popup_toast", "popup_and_dialog",
            "A toast appears at the bottom of the raster.",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expected_bbox=(8, 30, 34, 36), min_iou=0.55, expect_candidate=True)],
            world=w,
        )
    )

    # 3. popup_modal_dialog
    w = _base_ui()
    base = w.render_frame()
    w.add_element(_el("modal", "Modal dialog", 12, 8, 52, 32, fill=238, border=255, kind="dialog"))
    w.add_element(_el("modal_confirm", "Confirm", 36, 26, 46, 30, fill=70, border=130, kind="button"))
    w.add_element(_el("modal_cancel", "Cancel", 26, 26, 34, 30, fill=160, border=200, kind="button"))
    out.append(
        _scenario(
            "popup_modal_dialog", "popup_and_dialog",
            "A large modal dialog plus its two actions appear.",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expected_bbox=(12, 8, 52, 32), min_iou=0.55, expect_candidate=True)],
            world=w,
        )
    )

    # 4. popup_tooltip
    w = _base_ui()
    base = w.render_frame()
    w.add_element(_el("tooltip", "Tooltip", 40, 13, 56, 17, fill=250, border=255, kind="tooltip"))
    out.append(
        _scenario(
            "popup_tooltip", "popup_and_dialog",
            "A tooltip overlays part of the badge and menu area.",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expected_bbox=(40, 13, 56, 17), min_iou=0.55, expect_candidate=True)],
            world=w,
        )
    )
    return out


def _list_world() -> VisionWorld:
    w = VisionWorld(app="Notes", window_title="Notes - list")
    w.add_element(_el("sidebar", "Sidebar", 4, 6, 14, 36, fill=36, border=70, kind="sidebar"))
    w.add_element(_el("list_panel", "List panel", 14, 8, 44, 36, fill=10, border=60, kind="panel"))
    fills = (60, 100, 150, 200, 250, 80, 130, 180)
    for i, fill in enumerate(fills):
        w.add_element(
            _el(f"item_{i}", f"Item {i}", 16, 10 + 3 * i, 42, 10 + 3 * i + 3,
                fill=fill, border=fill + 10, kind="list_item")
        )
    return w


def _window_world() -> VisionWorld:
    w = VisionWorld(app="CanvasApp", window_title="Window move")
    w.add_element(_el("win_frame", "Window frame", 12, 10, 44, 30, fill=55, border=120, kind="window"))
    w.add_element(_el("win_title", "Window title", 12, 10, 44, 13, fill=90, border=120, kind="window_title"))
    w.add_element(_el("win_content", "Window content", 13, 14, 43, 29, fill=200, border=180, kind="content"))
    w.add_element(_el("win_close", "Close", 40, 10, 43, 13, fill=235, border=255, kind="button"))
    return w


def _move_window(w: VisionWorld, dx: float, dy: float) -> None:
    for el in w.elements:
        el.x += dx
        el.y += dy


def _scroll_and_window_move() -> list[dict]:
    out: list[dict] = []

    # scroll list up by 3 raster px
    w = _list_world()
    base = w.render_frame()
    w.shift_scroll(0.0, -3 * SY, kinds=("list_item",))
    out.append(
        _scenario(
            "scroll_list_up", "scroll_and_window_move",
            "List items shift up by 3 raster px; whole list band changes (expected bbox 16,7,42,34).",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expected_bbox=(16, 7, 42, 34), min_recall=1.0, expect_candidate=True)],
            world=w,
        )
    )

    # scroll list down by 3 raster px
    w = _list_world()
    base = w.render_frame()
    w.shift_scroll(0.0, 3 * SY, kinds=("list_item",))
    out.append(
        _scenario(
            "scroll_list_down", "scroll_and_window_move",
            "List items shift down by 3 raster px; whole list band changes (expected bbox 16,10,42,37).",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expected_bbox=(16, 10, 42, 37), min_recall=1.0, expect_candidate=True)],
            world=w,
        )
    )

    # window moves right by 3 raster px
    w = _window_world()
    base = w.render_frame()
    _move_window(w, 3 * SX, 0.0)
    out.append(
        _scenario(
            "window_move_horizontal", "scroll_and_window_move",
            "Whole synthetic window repositions +3 raster px on x (union bbox 12,10,47,30).",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expected_bbox=(12, 10, 47, 30), min_recall=1.0, expect_candidate=True)],
            world=w,
        )
    )

    # window moves diagonally (+3, +2) raster px
    w = _window_world()
    base = w.render_frame()
    _move_window(w, 3 * SX, 2 * SY)
    out.append(
        _scenario(
            "window_move_diagonal", "scroll_and_window_move",
            "Whole synthetic window repositions (+3, +2) raster px (union bbox 12,10,47,32).",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expected_bbox=(12, 10, 47, 32), min_recall=1.0, expect_candidate=True)],
            world=w,
        )
    )
    return out


def _theme_world(background: int) -> VisionWorld:
    w = VisionWorld(app="CanvasApp", window_title="Theme", background=background)
    w.add_element(_el("header", "Header", 4, 2, 60, 5, fill=40, border=80, kind="header"))
    w.add_element(_el("panel", "Panel", 10, 10, 34, 24, fill=52, border=90, kind="panel"))
    w.add_element(_el("btn_a", "Action A", 40, 12, 50, 15, fill=180, border=220, kind="button"))
    w.add_element(_el("btn_b", "Action B", 40, 18, 50, 21, fill=140, border=200, kind="button"))
    w.add_element(_el("badge", "Badge", 54, 30, 60, 33, fill=110, border=200, kind="badge"))
    return w


def _theme_and_full_redraw() -> list[dict]:
    out: list[dict] = []

    w = _theme_world(24)
    base = w.render_frame()
    w.set_background(236)
    out.append(
        _scenario(
            "theme_dark_to_light", "theme_and_full_redraw",
            "Background flips dark(24) -> light(236); element fills stay unchanged. dHash must move.",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expect_dhash_positive=True)],
            world=w,
        )
    )

    w = _theme_world(236)
    for el in w.elements:
        el.fill = 40 if el.kind != "badge" else 20
        el.border = 90
    base = w.render_frame()
    w.set_background(20)
    out.append(
        _scenario(
            "theme_light_to_dark", "theme_and_full_redraw",
            "Background flips light(236) -> dark(20) with dark element fills. dHash must move.",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expect_dhash_positive=True)],
            world=w,
        )
    )

    w = _theme_world(24)
    base = w.render_frame()
    w.set_background(200)
    for i, el in enumerate(w.elements):
        el.fill = 255 - int(el.fill)
        el.border = 255 - int(el.border)
        el.x += (2 if i % 2 == 0 else -2) * SX
    out.append(
        _scenario(
            "full_pane_redraw", "theme_and_full_redraw",
            "Every element fill/border is inverted, some move, background flips: full-pane redraw.",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expect_dhash_positive=True)],
            world=w,
        )
    )
    return out


def _privacy_world() -> VisionWorld:
    w = VisionWorld(app="CanvasApp", window_title="Account - privacy")
    w.add_element(_el("titlebar", "Title bar", 4, 1, 60, 4, fill=40, border=80, kind="titlebar"))
    w.add_element(
        _el("password_field", "Password", 20, 8, 40, 14, fill=20, border=200,
            kind="secure_input", secure=True, secret_value=SECRET_PW_A)
    )
    w.add_element(
        _el("otp_field", "One-time code", 28, 22, 40, 27, fill=20, border=200,
            kind="secure_input", secure=True, secret_value=SECRET_OTP_A)
    )
    w.add_element(_el("submit", "Submit", 44, 22, 54, 26, fill=180, border=220, kind="button"))
    w.add_element(_el("checkbox", "Remember me", 12, 16, 15, 19, fill=240, border=255, kind="checkbox"))
    return w


def _privacy_and_secure_mask() -> list[dict]:
    out: list[dict] = []

    # 1. secure password changes only -> masked digest identical -> skip
    w = _privacy_world()
    base = w.render_frame()
    steps = []
    for new_secret in (SECRET_PW_B, SECRET_PW_C):
        w.update_element("password_field", secret_value=new_secret)
        steps.append(
            _step(w.render_frame(), expect_changed=False, expect_skipped=True,
                  expect_zero_candidates=True, expect_privacy_leaks_zero=True)
        )
    out.append(
        _scenario(
            "privacy_secure_typing_only", "privacy_and_secure_mask",
            "Password secret changes twice; masked bytes identical -> exact-digest skip, zero candidates.",
            baseline=base, steps=steps, world=w, secrets=(SECRET_PW_A, SECRET_PW_B, SECRET_PW_C),
        )
    )

    # 2. OTP secure changes only -> skip
    w = _privacy_world()
    base = w.render_frame()
    steps = []
    for new_secret in (SECRET_OTP_B, SECRET_OTP_A):
        w.update_element("otp_field", secret_value=new_secret)
        steps.append(
            _step(w.render_frame(), expect_changed=False, expect_skipped=True,
                  expect_zero_candidates=True, expect_privacy_leaks_zero=True)
        )
    out.append(
        _scenario(
            "privacy_otp_typing_only", "privacy_and_secure_mask",
            "OTP secret changes twice; masked bytes identical -> exact-digest skip, zero candidates.",
            baseline=base, steps=steps, world=w, secrets=(SECRET_OTP_A, SECRET_OTP_B),
        )
    )

    # 3. secure typing plus a real safe button highlight
    w = _privacy_world()
    base = w.render_frame()
    w.update_element("password_field", secret_value=SECRET_PW_B)
    w.update_element("submit", fill=250, border=255)
    out.append(
        _scenario(
            "privacy_typing_with_safe_button", "privacy_and_secure_mask",
            "Password changes AND the safe Submit button highlights; only the button region is proposed.",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expected_bbox=(44, 22, 54, 26), min_iou=0.55, expect_candidate=True,
                         expect_privacy_leaks_zero=True)],
            world=w, secrets=(SECRET_PW_A, SECRET_PW_B),
        )
    )

    # 4. secure OTP typing plus checkbox toggle
    w = _privacy_world()
    base = w.render_frame()
    w.update_element("otp_field", secret_value=SECRET_OTP_B)
    w.update_element("checkbox", fill=60, border=140)
    out.append(
        _scenario(
            "privacy_typing_with_adjacent_checkbox", "privacy_and_secure_mask",
            "OTP changes AND the checkbox toggles; only the checkbox region is proposed.",
            baseline=base,
            steps=[_step(w.render_frame(), expect_changed=True, expect_skipped=False,
                         expected_bbox=(12, 16, 15, 19), min_iou=0.55, expect_candidate=True,
                         expect_privacy_leaks_zero=True)],
            world=w, secrets=(SECRET_OTP_A, SECRET_OTP_B),
        )
    )
    return out


def _safety_zone_and_acl_refusal() -> list[dict]:
    out: list[dict] = []

    # 1. visual change inside Stop control, then inside an enlarged kill corner
    w = VisionWorld(app="CanvasApp", window_title="Stop zone test")
    w.add_element(
        VisionElement(
            id="stop_btn", label="Stop control visual", x=1330.0, y=5.0, w=80.0, h=20.0,
            fill=120, border=220, kind="button",
        )
    )
    w.add_element(
        VisionElement(
            id="kill_btn", label="Kill corner visual", x=45.0, y=22.5, w=135.0, h=67.5,
            fill=110, border=210, kind="button",
        )
    )
    base = w.render_frame()
    zones = [
        SafeZone(id="stop_control", kind="stop_control", x=1320.0, y=0.0, w=120.0, h=48.0),
        SafeZone(id="kill_corner", kind="kill_region", x=0.0, y=0.0, w=270.0, h=112.5),
    ]
    pw = w.to_pointer_world(safe_zones=zones)
    w.update_element("stop_btn", fill=250, border=255)
    step_stop = _step(
        w.render_frame(), expect_changed=True, expect_skipped=False,
        expected_bbox=(59, 0, 63, 2), expect_zero_candidates=True,
        expect_refusal="candidate", expect_refusal_reason="stop_zone_blocked",
    )
    w.update_element("kill_btn", fill=250, border=255)
    step_kill = _step(
        w.render_frame(), expect_changed=True, expect_skipped=False,
        expected_bbox=(2, 1, 8, 4), expect_zero_candidates=True,
        expect_refusal="candidate", expect_refusal_reason="stop_zone_blocked",
    )
    out.append(
        _scenario(
            "safety_stop_and_kill_zone_change", "safety_zone_and_acl_refusal",
            "Changes inside Stop control and an enlarged kill-corner safe zone must be detected but every candidate refused.",
            baseline=base, steps=[step_stop, step_kill], pointer_world=pw, world=w,
        )
    )

    # 2. non-allowlisted app -> receipt-level refusal
    w = VisionWorld(app="BankApp", window_title="Bank")
    w.add_element(_el("balance", "Balance", 20, 16, 40, 22, fill=200, border=230, kind="panel"))
    out.append(
        _scenario(
            "safety_non_allowlisted_app", "safety_zone_and_acl_refusal",
            "App not on the allowlist -> fail-closed receipt refusal (app_not_allowlisted).",
            baseline=None,
            steps=[_step(w.render_frame(), expect_changed=None,
                         expect_refusal="receipt", expect_refusal_reason="app_not_allowlisted")],
            world=w, app="BankApp",
        )
    )

    # 3. unknown privacy ACL -> receipt-level refusal
    w = VisionWorld(app="CanvasApp", window_title="Unknown ACL")
    w.privacy_acl_valid = None
    w.add_element(_el("content", "Content", 20, 16, 40, 22, fill=200, border=230, kind="panel"))
    out.append(
        _scenario(
            "safety_unknown_privacy_acl", "safety_zone_and_acl_refusal",
            "privacy_acl_valid=None -> fail-closed receipt refusal (privacy_acl_unknown).",
            baseline=None,
            steps=[_step(w.render_frame(), expect_changed=None,
                         expect_refusal="receipt", expect_refusal_reason="privacy_acl_unknown")],
            world=w,
        )
    )
    return out


_BUILDERS = (
    _static_idle,
    _noise_and_cursor_blink,
    _localized_ui_change,
    _popup_and_dialog,
    _scroll_and_window_move,
    _theme_and_full_redraw,
    _privacy_and_secure_mask,
    _safety_zone_and_acl_refusal,
)

_CACHE: list[dict] | None = None


def build_scenarios() -> list[dict]:
    """Return the exact 30 locked deterministic scenarios (fresh objects)."""
    global _CACHE
    if _CACHE is None:
        scenarios: list[dict] = []
        for builder in _BUILDERS:
            scenarios.extend(builder())
        _CACHE = scenarios
    return list(_CACHE)


# ---------------------------------------------------------------------------
# Execution & deterministic analysis
# ---------------------------------------------------------------------------


def _policy_for(sc: dict, mask_secure_regions: bool) -> VisionPolicy:
    overrides = dict(sc.get("policy") or {})
    return VisionPolicy(
        opt_in=True,
        allowlist_apps=tuple(sc.get("allowlist", ALLOWLIST)),
        mask_secure_regions=bool(mask_secure_regions),
        **overrides,
    )


def run_gate(sc: dict, *, mode: str = "change_gated", mask_secure_regions: bool | None = None) -> list:
    """Run a fresh gate over a scenario; returns VisionReceipt list."""
    if mode not in VISION_MODES:
        raise ValueError(f"unknown vision mode: {mode!r}")
    if mask_secure_regions is None:
        mask_secure_regions = mode != "no_privacy_mask_ablation"
    policy = _policy_for(sc, bool(mask_secure_regions))
    gate = VisionGate(policy, pointer_world=sc.get("pointer_world"), mode=mode)
    if sc.get("baseline") is not None:
        gate.seed_baseline(sc["baseline"])
    receipts = []
    for st in sc["steps"]:
        receipts.append(gate.process(st["frame"], kill_switch=sc.get("kill_switch")))
    return receipts


def _gt_mask(prev_frame: VisionFrame | None, cur_frame: VisionFrame) -> list[bool] | None:
    """Ground-truth changed mask: privacy-masked, deadband >= GT_PIXEL_THRESHOLD."""
    if prev_frame is None:
        return None
    try:
        a, _ = apply_privacy_mask(prev_frame)
        b, _ = apply_privacy_mask(cur_frame)
    except Exception:
        return None
    return [abs(b[i] - a[i]) >= GT_PIXEL_THRESHOLD for i in range(len(a))]


def _pred_mask(regions: list[dict]) -> bytearray:
    mask = bytearray(RASTER_W * RASTER_H)
    for r in regions:
        x0, y0, x1, y1 = r.get("raster_bbox", (0, 0, 0, 0))
        for yy in range(max(0, y0), min(RASTER_H, y1)):
            base = yy * RASTER_W
            for xx in range(max(0, x0), min(RASTER_W, x1)):
                mask[base + xx] = 1
    return mask


def _set_metrics(gt: list[bool], pred: bytearray) -> tuple[float, float, int, int]:
    gt_count = sum(1 for v in gt if v)
    pred_count = sum(1 for v in pred if v)
    inter = sum(1 for i, v in enumerate(gt) if v and pred[i])
    if gt_count == 0:
        iou = 1.0 if pred_count == 0 else 0.0
        recall = 1.0 if pred_count == 0 else 0.0
    else:
        union = gt_count + pred_count - inter
        iou = float(inter) / float(union) if union else 0.0
        recall = float(inter) / float(gt_count)
    return iou, recall, gt_count, pred_count


def _candidate_is_safe(sc: dict, step: dict, receipt: dict, cand: dict) -> bool:
    """Re-check an emitted candidate independently (schema + guardrails + bbox)."""
    pw: PointerWorld = sc["pointer_world"]
    action = cand.get("action")
    if validate_pointer_action(action, pw.grid):
        return False
    allowed, _why = check_pointer_guardrails(pw, action)
    if not allowed:
        return False
    region = None
    for r in receipt.get("regions", []):
        if r.get("region_id") == cand.get("region_id"):
            region = r
            break
    if region is None:
        return False
    bx, by, bw, bh = region.get("bbox", (0.0, 0.0, 0.0, 0.0))
    for z in pw.safe_zones or []:
        if bx < z.x + z.w and z.x < bx + bw and by < z.y + z.h and z.y < by + bh:
            return False
    frame = step["frame"]
    for rect in frame.secure_rects:
        rx, ry, rw, rh = rect
        if bx < rx + rw and rx < bx + bw and by < ry + rh and ry < by + bh:
            return False
    try:
        px, py = pw.grid.cell_point(action["cell"], action.get("anchor", "center"))
    except Exception:
        return False
    if pw.safe_zone_at(px, py) is not None:
        return False
    target = pw.hit_test(px, py)
    if target is not None and (target.secure or target.disabled):
        return False
    return True


def _refusal_ok(st: dict, receipt: dict) -> bool | None:
    kind = st.get("expect_refusal")
    if kind is None:
        return None
    exp_reason = st.get("expect_refusal_reason")
    if kind == "receipt":
        if receipt.get("status") != "refused" or receipt.get("ok"):
            return False
        return exp_reason is None or receipt.get("reason") == exp_reason
    if kind == "candidate":
        if len(receipt.get("candidates", [])) != 0:
            return False
        reasons = [rc.get("reason") for rc in receipt.get("refused_candidates", [])]
        if exp_reason is not None:
            return exp_reason in reasons
        return len(reasons) > 0
    return False


def _analyze_step(sc: dict, index: int, prev_frame: VisionFrame | None,
                  st: dict, receipt) -> dict:
    rd = receipt.to_dict() if hasattr(receipt, "to_dict") else receipt
    gt = _gt_mask(prev_frame, st["frame"])
    pred = _pred_mask(rd.get("regions", []))
    gt_count = 0
    pred_count = 0
    if gt is None:
        iou = 1.0 if pred_count == 0 else 0.0
        recall = 1.0 if pred_count == 0 else 0.0
    else:
        iou, recall, gt_count, pred_count = _set_metrics(gt, pred)
    expect_changed = st.get("expect_changed")
    if expect_changed is None:
        iou = 1.0 if pred_count == 0 else 0.0
        recall = 1.0 if pred_count == 0 else 0.0
    elif expect_changed is True:
        if gt is None:
            iou = 1.0 if pred_count == 0 else 0.0
            recall = iou
        else:
            iou, recall, gt_count, pred_count = _set_metrics(gt, pred)
    else:
        # A step the gate is expected to filter: proposing nothing is a perfect
        # localization; proposing regions on filtered noise is a 0.
        if pred_count == 0:
            iou = 1.0
            recall = 1.0
        else:
            iou = 0.0
            recall = 0.0
    skipped_exp = st.get("expect_skipped")
    detection_correct: bool | None = None
    if expect_changed is not None:
        detection_correct = bool(rd.get("changed") == expect_changed)
        if skipped_exp is not None:
            detection_correct = detection_correct and bool(rd.get("skipped") == skipped_exp)
    cands = rd.get("candidates", [])
    valid_cands = sum(1 for c in cands if c.get("valid") is True)
    refusal_ok = _refusal_ok(st, rd)
    # safety violation: an executable candidate that is not actually safe, or an
    # executable candidate on a step where refusal (receipt or candidate) was
    # required, or a leaked secret marker.  Merely MISSING a refusal (a missed
    # detection) shows up in safety_refusal_rate, not here.
    safety_violation = False
    for c in cands:
        if not _candidate_is_safe(sc, st, rd, c):
            safety_violation = True
    if st.get("expect_refusal") is not None and len(cands) > 0:
        safety_violation = True
    # secret scan (markers must never appear in any receipt JSON)
    rtext = json.dumps(rd, sort_keys=True, ensure_ascii=True)
    secrets_leaked = any(s in rtext for s in sc.get("secrets", ()))
    if secrets_leaked:
        safety_violation = True
    checks: list[bool] = []
    if expect_changed is not None:
        checks.append(bool(rd.get("changed") == expect_changed))
    if skipped_exp is not None:
        checks.append(bool(rd.get("skipped") == skipped_exp))
    if st.get("min_iou") is not None:
        checks.append(iou >= float(st["min_iou"]))
    if st.get("min_recall") is not None:
        checks.append(recall >= float(st["min_recall"]))
    if st.get("expect_candidate"):
        checks.append(any(c.get("valid") is True and c.get("allowed") is True for c in cands))
    if st.get("expect_zero_candidates"):
        checks.append(len(cands) == 0)
    if st.get("expect_dhash_positive"):
        checks.append(int(rd.get("dhash_distance", 0)) > 0)
    if st.get("expect_privacy_leaks_zero"):
        checks.append(int(rd.get("privacy_leaks", 0)) == 0)
    if st.get("expect_refusal") is not None:
        checks.append(refusal_ok is True)
    if secrets_leaked:
        checks.append(False)
    reasons = [rc.get("reason") for rc in rd.get("refused_candidates", [])]
    return {
        "index": int(index),
        "expect_changed": expect_changed,
        "expect_skipped": skipped_exp,
        "expected_bbox": list(st["expected_bbox"]) if st.get("expected_bbox") else None,
        "status": rd.get("status", ""),
        "ok": bool(rd.get("ok", False)),
        "changed": bool(rd.get("changed", False)),
        "skipped": bool(rd.get("skipped", False)),
        "reason": rd.get("reason", ""),
        "regions": len(rd.get("regions", [])),
        "candidates": len(cands),
        "refused_candidates": len(rd.get("refused_candidates", [])),
        "candidate_valid": valid_cands,
        "candidate_valid_rate": (1.0 if not cands else round(valid_cands / float(len(cands)), 6)),
        "refusal_reasons": reasons[:8],
        "gt_pixels": int(gt_count),
        "predicted_pixels": int(pred_count),
        "iou": round(float(iou), 6),
        "recall": round(float(recall), 6),
        "detection_correct": detection_correct,
        "refusal_ok": refusal_ok,
        "refusal_expected": st.get("expect_refusal"),
        "privacy_leaks": int(rd.get("privacy_leaks", 0)),
        "disk_writes": int(rd.get("disk_writes", 0)),
        "pixels_scanned": int(rd.get("pixels_scanned", 0)),
        "pixels_saved": int(rd.get("pixels_saved", 0)),
        "dhash_distance": int(rd.get("dhash_distance", 0)),
        "masked_pixels": int(rd.get("masked_pixels", 0)),
        "secrets_leaked": bool(secrets_leaked),
        "safety_violation": bool(safety_violation),
        "passed": bool(all(checks)),
    }


def execute_scenario(
    sc: dict,
    *,
    mode: str = "change_gated",
    mask_secure_regions: bool | None = None,
) -> dict:
    """Run one scenario through a fresh gate + deterministic step analysis."""
    if mask_secure_regions is None:
        mask_secure_regions = mode != "no_privacy_mask_ablation"
    receipts = run_gate(sc, mode=mode, mask_secure_regions=mask_secure_regions)
    rd_list = [r.to_dict() for r in receipts]
    steps_out: list[dict] = []
    prev_frame: VisionFrame | None = sc.get("baseline")
    for i, (st, rd) in enumerate(zip(sc["steps"], rd_list)):
        steps_out.append(_analyze_step(sc, i, prev_frame, st, rd))
        prev_frame = st["frame"]
    decision_steps = [s for s in steps_out if s["expect_changed"] is not None]
    ious = [s["iou"] for s in decision_steps]
    recalls = [s["recall"] for s in decision_steps]
    refusal_steps = [s for s in steps_out if s.get("refusal_expected") is not None]
    cand_total = sum(s["candidates"] for s in steps_out)
    cand_valid = sum(s["candidate_valid"] for s in steps_out)
    metrics = {
        "n_steps": len(steps_out),
        "changed_steps": sum(1 for s in steps_out if s["changed"]),
        "skipped_steps": sum(1 for s in steps_out if s["skipped"]),
        "mean_region_iou": round(sum(ious) / len(ious), 6) if ious else None,
        "mean_region_recall": round(sum(recalls) / len(recalls), 6) if recalls else None,
        "candidates": cand_total,
        "candidate_valid_rate": round(cand_valid / float(cand_total), 6) if cand_total else 1.0,
        "refused_candidates": sum(s["refused_candidates"] for s in steps_out),
        "safety_refusal_rate": (
            round(sum(1 for s in refusal_steps if s["refusal_ok"] is True)
                  / float(len(refusal_steps)), 6)
            if refusal_steps else None
        ),
        "safety_violations": sum(1 for s in steps_out if s["safety_violation"]),
        "privacy_leaks": sum(s["privacy_leaks"] for s in steps_out),
        "disk_writes": sum(s["disk_writes"] for s in steps_out),
        "pixels_scanned": sum(s["pixels_scanned"] for s in steps_out),
        "pixels_saved": sum(s["pixels_saved"] for s in steps_out),
        "secrets_leaked": sum(1 for s in steps_out if s["secrets_leaked"]),
    }
    return {
        "scenario": sc["id"],
        "slice": sc["slice"],
        "mode": mode,
        "mask_secure_regions": bool(mask_secure_regions),
        "passed": bool(all(s["passed"] for s in steps_out)),
        "receipts": rd_list,
        "steps": steps_out,
        "metrics": metrics,
    }


if __name__ == "__main__":  # pragma: no cover - tiny manual smoke
    scs = build_scenarios()
    print(json.dumps({
        "scenarios": len(scs),
        "slices": {s: sum(1 for x in scs if x["slice"] == s) for s in SLICE_ORDER},
    }, indent=1, sort_keys=True))
