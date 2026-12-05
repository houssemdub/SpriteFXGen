"""Procedural pixel-art animation engine.

Synthesizes living, fluid game animation states (idle, walk, attack, hurt, death)
from a single base sprite while strictly preserving pixel grid alignment and palette lock.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from PIL import Image

from .normalize import get_bounding_box
from .palette import snap_to_palette

ActionType = Literal["idle", "walk", "attack", "hurt", "death"]


def _get_pixel_segments(img: Image.Image) -> tuple[np.ndarray, int, int, int, int]:
    """Analyze opaque pixels and return bounding dimensions."""
    arr = np.array(img.convert("RGBA"))
    bbox = get_bounding_box(img)
    if bbox is None:
        return arr, 0, 0, img.width, img.height
    min_x, min_y, max_x, max_y = bbox
    return arr, min_x, min_y, max_x, max_y


def animate_idle(
    base_img: Image.Image,
    num_frames: int = 6,
    bob_px: int = 1,
    palette_colors: np.ndarray | None = None,
) -> list[Image.Image]:
    """Synthesize a breathing / idling animation loop with vertical sine wave and subtle squash."""
    w, h = base_img.size
    arr, min_x, min_y, max_x, max_y = _get_pixel_segments(base_img)
    bbox_h = max_y - min_y
    frames: list[Image.Image] = []

    for i in range(num_frames):
        phase = (i / num_frames) * 2 * math.pi
        # Vertical displacement: 0 -> bob_px -> 0 -> -bob_px
        dy = int(round(math.sin(phase) * bob_px))
        # Subtle breathing expansion at peak of inhale
        breathe = 1 if (math.sin(phase) > 0.6 and bbox_h > 16) else 0

        dst = np.zeros_like(arr)
        for y in range(min_y, max_y):
            # Anchor feet: upper torso expands slightly more than feet
            rel_h = (max_y - y) / max(1, bbox_h)
            pixel_dy = int(round(dy * rel_h))
            target_y = y + pixel_dy - breathe

            if 0 <= target_y < h:
                # Slight horizontal chest expansion on breathe
                if breathe and rel_h > 0.4 and rel_h < 0.8:
                    row = arr[y, :]
                    opaque_indices = np.where(row[:, 3] > 0)[0]
                    if len(opaque_indices) > 2:
                        left_idx = opaque_indices[0]
                        right_idx = opaque_indices[-1]
                        dst[target_y, :] = row
                        # Widen chest by 1px on left/right if in bounds
                        if left_idx > 0:
                            dst[target_y, left_idx - 1] = row[left_idx]
                        if right_idx < w - 1:
                            dst[target_y, right_idx + 1] = row[right_idx]
                        continue
                dst[target_y, :] = arr[y, :]

        frame = Image.fromarray(dst, mode="RGBA")
        if palette_colors is not None and len(palette_colors):
            frame = snap_to_palette(frame, palette_colors)
        frames.append(frame)

    return frames


def animate_walk(
    base_img: Image.Image,
    num_frames: int = 8,
    stride_px: int = 2,
    palette_colors: np.ndarray | None = None,
) -> list[Image.Image]:
    """Synthesize an 8-frame cyclic walk/run stride with rhythmic foot movement, torso drop, and tilt."""
    w, h = base_img.size
    arr, min_x, min_y, max_x, max_y = _get_pixel_segments(base_img)
    bbox_h = max_y - min_y
    frames: list[Image.Image] = []

    # 8-step walk cycle: Contact, Down, Passing, Up, Contact, Down, Passing, Up
    y_offsets = [0, 1, 0, -1, 0, 1, 0, -1]
    tilt_offsets = [1, 1, 0, -1, -1, -1, 0, 1]

    for i in range(num_frames):
        dy = y_offsets[i % len(y_offsets)]
        tilt = tilt_offsets[i % len(tilt_offsets)]
        leg_phase = math.sin((i / num_frames) * 2 * math.pi)

        dst = np.zeros_like(arr)
        mid_y = min_y + int(bbox_h * 0.65)  # Hip division

        for y in range(min_y, max_y):
            target_y = y + dy
            if not (0 <= target_y < h):
                continue

            if y < mid_y:
                # Upper body: slight forward/backward tilt
                shift_x = tilt
                for x in range(min_x, max_x):
                    target_x = x + shift_x
                    if 0 <= target_x < w and arr[y, x, 3] > 0:
                        dst[target_y, target_x] = arr[y, x]
            else:
                # Lower body / legs: stride displacement
                rel_leg = (y - mid_y) / max(1, max_y - mid_y)
                foot_dx = int(round(leg_phase * stride_px * rel_leg))
                for x in range(min_x, max_x):
                    target_x = x + foot_dx
                    if 0 <= target_x < w and arr[y, x, 3] > 0:
                        dst[target_y, target_x] = arr[y, x]

        frame = Image.fromarray(dst, mode="RGBA")
        if palette_colors is not None and len(palette_colors):
            frame = snap_to_palette(frame, palette_colors)
        frames.append(frame)

    return frames


def animate_attack(
    base_img: Image.Image,
    num_frames: int = 6,
    palette_colors: np.ndarray | None = None,
) -> list[Image.Image]:
    """Synthesize a 6-frame combat strike: Anticipation, Lunge, Impact Strike with Slash Trail, Recovery."""
    w, h = base_img.size
    arr, min_x, min_y, max_x, max_y = _get_pixel_segments(base_img)
    frames: list[Image.Image] = []

    # Sequence keyframes:
    # 0: Anticipation (pull back, lean -2px)
    # 1: Ready / Windup (crouch -1px y, -3px x)
    # 2: Strike Lunge (+4px forward, stretch +1px)
    # 3: Impact Hit with Slash Energy Arc (+5px forward)
    # 4: Recoil (+2px x)
    # 5: Return to Ready (+0px x)
    shifts = [(-2, 0), (-3, 1), (4, 0), (5, 0), (2, 0), (0, 0)]

    for idx, (dx, dy) in enumerate(shifts):
        dst = np.zeros_like(arr)
        # Shift character pixels
        for y in range(h):
            ty = y + dy
            if not (0 <= ty < h):
                continue
            for x in range(w):
                tx = x + dx
                if 0 <= tx < w and arr[y, x, 3] > 0:
                    dst[ty, tx] = arr[y, x]

        # On impact frame (3), draw a dynamic pixelated slash arc
        if idx in (2, 3):
            lead_x = min(w - 2, max_x + dx + 3)
            center_y = (min_y + max_y) // 2
            slash_color = [255, 250, 200, 255] if idx == 3 else [220, 240, 255, 255]
            arc_pts = [
                (lead_x - 3, center_y - 8),
                (lead_x, center_y - 4),
                (lead_x + 2, center_y),
                (lead_x + 1, center_y + 5),
                (lead_x - 2, center_y + 9),
            ]
            for px, py in arc_pts:
                if 0 <= px < w and 0 <= py < h:
                    dst[py, px] = slash_color
                    if px + 1 < w:
                        dst[py, px + 1] = [200, 230, 255, 200]

        frame = Image.fromarray(dst, mode="RGBA")
        if palette_colors is not None and len(palette_colors):
            frame = snap_to_palette(frame, palette_colors)
        frames.append(frame)

    return frames


def animate_hurt(
    base_img: Image.Image,
    num_frames: int = 4,
    palette_colors: np.ndarray | None = None,
) -> list[Image.Image]:
    """Synthesize a 4-frame impact reaction: Damage Flash, Knockback Jolt, Shake, Recovery."""
    w, h = base_img.size
    arr, min_x, min_y, max_x, max_y = _get_pixel_segments(base_img)
    frames: list[Image.Image] = []

    # Sequence:
    # 0: Hit impact flash (white/light highlight)
    # 1: Backward knockback (-3px x, -1px y lift)
    # 2: Settling recoil (-1px x, +1px y)
    # 3: Return to stance (0px x, 0px y)
    offsets = [(0, 0), (-3, -1), (-1, 1), (0, 0)]

    for idx, (dx, dy) in enumerate(offsets):
        dst = np.zeros_like(arr)
        for y in range(h):
            ty = y + dy
            if not (0 <= ty < h):
                continue
            for x in range(w):
                tx = x + dx
                if 0 <= tx < w and arr[y, x, 3] > 0:
                    if idx == 0:
                        # White flash on frame 0
                        dst[ty, tx] = [250, 250, 250, 255]
                    else:
                        dst[ty, tx] = arr[y, x]

        frame = Image.fromarray(dst, mode="RGBA")
        if palette_colors is not None and len(palette_colors):
            frame = snap_to_palette(frame, palette_colors)
        frames.append(frame)

    return frames


def animate_death(
    base_img: Image.Image,
    num_frames: int = 7,
    palette_colors: np.ndarray | None = None,
) -> list[Image.Image]:
    """Synthesize a 7-frame dramatic collapse: Stagger, Buckling Knees, Ground Impact, and Final Rest."""
    w, h = base_img.size
    arr, min_x, min_y, max_x, max_y = _get_pixel_segments(base_img)
    bbox_h = max(1, max_y - min_y)
    bbox_w = max(1, max_x - min_x)
    frames: list[Image.Image] = []

    for i in range(num_frames):
        progress = i / (num_frames - 1)  # 0.0 to 1.0
        dst = np.zeros_like(arr)

        if progress < 0.2:
            # Stage 1: Hit stagger backward
            dx = int(round(-2 * (progress / 0.2)))
            for y in range(min_y, max_y):
                for x in range(min_x, max_x):
                    if arr[y, x, 3] > 0 and 0 <= x + dx < w:
                        dst[y, x + dx] = arr[y, x]
        elif progress < 0.6:
            # Stage 2: Knees buckle, torso squashes downward
            sub = (progress - 0.2) / 0.4
            squash = 1.0 - (sub * 0.4)  # Height reduces by up to 40%
            dx = -2 - int(round(sub * 2))
            for y in range(min_y, max_y):
                rel = (max_y - y) * squash
                ty = int(round(max_y - rel))
                if 0 <= ty < h:
                    for x in range(min_x, max_x):
                        tx = x + dx
                        if 0 <= tx < w and arr[y, x, 3] > 0:
                            dst[ty, tx] = arr[y, x]
        else:
            # Stage 3: Settle flat on the ground
            sub = (progress - 0.6) / 0.4
            flat_h = max(3, int(round(bbox_h * (0.35 - sub * 0.15))))
            dx = -4
            for y in range(min_y, max_y):
                # Flatten vertically against ground anchor max_y
                norm_y = (y - min_y) / bbox_h
                ty = max_y - flat_h + int(round(norm_y * flat_h))
                if 0 <= ty < h:
                    # Slight horizontal spread as body lies flat
                    spread = int(round(sub * 2))
                    for x in range(min_x, max_x):
                        rel_x = (x - min_x) / bbox_w
                        tx = min_x + dx - spread + int(round(rel_x * (bbox_w + spread * 2)))
                        if 0 <= tx < w and arr[y, x, 3] > 0:
                            dst[ty, tx] = arr[y, x]

        frame = Image.fromarray(dst, mode="RGBA")
        if palette_colors is not None and len(palette_colors):
            frame = snap_to_palette(frame, palette_colors)
        frames.append(frame)

    return frames


def generate_action_suite(
    base_img: Image.Image,
    actions: list[ActionType] | None = None,
    palette_colors: np.ndarray | None = None,
) -> dict[str, list[Image.Image]]:
    """Generate all requested action states for a sprite."""
    target_actions = actions or ["idle", "walk", "attack", "hurt", "death"]
    suite: dict[str, list[Image.Image]] = {}

    for act in target_actions:
        if act == "idle":
            suite["idle"] = animate_idle(base_img, palette_colors=palette_colors)
        elif act == "walk":
            suite["walk"] = animate_walk(base_img, palette_colors=palette_colors)
        elif act == "attack":
            suite["attack"] = animate_attack(base_img, palette_colors=palette_colors)
        elif act == "hurt":
            suite["hurt"] = animate_hurt(base_img, palette_colors=palette_colors)
        elif act == "death":
            suite["death"] = animate_death(base_img, palette_colors=palette_colors)

    return suite
