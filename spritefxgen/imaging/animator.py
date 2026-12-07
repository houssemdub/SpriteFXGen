"""Procedural pixel-art animation engine.

Version 2 is silhouette-aware: every sprite is analysed into a lightweight rig
(head / torso / legs / lateral limbs), classified as humanoid, winged, quadruped
or blob, and animated by inverse-warping the original pixels with smooth
displacement fields.  Because we sample the source image backwards, limbs and
wings never tear or leave holes, and the output stays on the pixel grid.

Everything is deterministic: no wall clock, no unseeded RNG.  Generated frames
are snapped back to the project palette when one is supplied.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image

from .normalize import get_bounding_box
from .palette import parse_palette, snap_to_palette

ActionType = Literal["idle", "afk", "walk", "run", "crouch", "jump", "attack", "hurt", "death"]
Archetype = Literal["humanoid", "winged", "quadruped", "blob"]

ALL_ACTIONS: tuple[ActionType, ...] = (
    "idle",
    "afk",
    "walk",
    "run",
    "crouch",
    "jump",
    "attack",
    "hurt",
    "death",
)
LOOPING_ACTIONS: frozenset[str] = frozenset({"idle", "afk", "walk", "run", "crouch"})


@dataclass(frozen=True)
class ActionSpec:
    """Recommended frame count, playback rate and one-line description."""

    frames: int
    fps: int
    loop: bool
    note: str
    # Relative time each frame should stay on screen (one-shot animations only).
    weights: tuple[float, ...] = ()


ACTION_SPECS: dict[ActionType, ActionSpec] = {
    "idle": ActionSpec(8, 8, True, "breathing loop with chest rise and head lag"),
    "afk": ActionSpec(16, 6, True, "slow relaxed sway for a character left unattended"),
    "walk": ActionSpec(8, 12, True, "alternating stride with contact bobs and arm swing"),
    "run": ActionSpec(8, 16, True, "fast stride with forward lean and airborne bounce"),
    "crouch": ActionSpec(6, 8, True, "low guarded stance with compressed breathing"),
    "jump": ActionSpec(
        10,
        12,
        False,
        "crouch, launch, apex, fall, land and recover",
        (1.3, 1.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 1.3, 1.1),
    ),
    "attack": ActionSpec(
        8,
        14,
        False,
        "anticipation, lunge, slash arc, impact and recovery",
        (1.3, 1.0, 0.8, 0.7, 0.6, 0.8, 1.0, 1.2),
    ),
    "hurt": ActionSpec(5, 14, False, "hit flash, knockback, shake and settle", (0.8, 1.0, 0.9, 0.9, 1.2)),
    "death": ActionSpec(
        9,
        10,
        False,
        "stagger, buckle, fall and settle flat",
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 1.2, 1.3, 1.4),
    ),
}

# Gameplay events keyed to the tuned action frames: (frame index, event name).
# These travel into asset metadata and the atlas manifest so engines can trigger
# footsteps, hits and landings without hand-authoring them.
ACTION_EVENTS: dict[ActionType, tuple[tuple[int, str], ...]] = {
    "walk": ((0, "footstep"), (4, "footstep")),
    "run": ((0, "footstep"), (4, "footstep")),
    "jump": ((0, "takeoff"), (7, "land")),
    "attack": ((4, "hit"),),
    "hurt": ((0, "hit"),),
}

# A 64px character renders into a 96px action canvas so jumps and weapon arcs
# have room; the feet pivot stays on one fixed spot for every action.
ACTION_CANVAS_PIVOT: tuple[float, float] = (0.5, 0.78)


def action_canvas_size(size: int) -> int:
    """Shared action-canvas side length for a still sprite of ``size`` pixels."""
    return max(size + 8, int(round(size * 1.5)))


@dataclass(frozen=True)
class SpriteRig:
    """Cheap geometric rig inferred from a single sprite's silhouette."""

    width: int
    height: int
    left: int
    top: int
    right: int  # exclusive
    bottom: int  # exclusive
    cx: float
    ground: int
    neck_y: int
    hip_y: int
    shoulder_y: int
    archetype: Archetype
    core_half: float
    head_half: float
    mask: np.ndarray

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.right, self.bottom

    @property
    def height_px(self) -> int:
        return max(1, self.bottom - self.top)

    @property
    def width_px(self) -> int:
        return max(1, self.right - self.left)


def _smoothstep(x: np.ndarray | float) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) runs of True in a 1-D boolean array."""
    padded = np.concatenate(([False], row, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)]


def analyze_sprite(image: Image.Image, archetype_hint: Archetype | None = None) -> SpriteRig:
    """Infer body proportions and an archetype from a sprite's alpha silhouette.

    ``archetype_hint`` lets callers override the geometric guess with metadata
    (for example, a caption that names a fox or a harpy).
    """
    rgba = image.convert("RGBA")
    arr = np.array(rgba)
    mask = arr[:, :, 3] > 0
    bbox = get_bounding_box(rgba)
    if bbox is None:
        return SpriteRig(
            width=rgba.width,
            height=rgba.height,
            left=0,
            top=0,
            right=0,
            bottom=0,
            cx=rgba.width / 2,
            ground=rgba.height,
            neck_y=0,
            hip_y=0,
            shoulder_y=0,
            archetype="blob",
            core_half=1.0,
            head_half=1.0,
            mask=mask,
        )

    left, top, right, bottom = bbox
    width_px = max(1, right - left)
    height_px = max(1, bottom - top)
    cx = (left + right - 1) / 2.0
    row_widths = mask.sum(axis=1).astype(np.float64)

    # --- Neck: the narrowest row in the upper 15-46% band, if it pinches. ---
    neck_y = top + int(round(height_px * 0.30))
    lo, hi = top + max(1, int(height_px * 0.14)), top + max(2, int(height_px * 0.46))
    if hi - lo >= 3:
        segment = row_widths[lo:hi]
        smoothed = np.convolve(segment, np.ones(3) / 3.0, mode="same")
        idx = int(np.argmin(smoothed))
        head_peak = float(row_widths[top : lo + 1].max()) if lo > top else float(segment.max())
        if smoothed[idx] <= max(1.0, 0.84 * head_peak):
            neck_y = lo + idx

    # --- Hip: narrowest row in the lower-middle band. ---
    hip_y = top + int(round(height_px * 0.64))
    lo2, hi2 = top + int(height_px * 0.46), top + int(height_px * 0.80)
    if hi2 - lo2 >= 3:
        segment = row_widths[lo2:hi2]
        smoothed = np.convolve(segment, np.ones(3) / 3.0, mode="same")
        idx = int(np.argmin(smoothed))
        upper_peak = float(row_widths[top:lo2].max()) if lo2 > top else float(segment.max())
        if smoothed[idx] <= max(1.0, 0.82 * upper_peak):
            hip_y = lo2 + idx

    neck_y = max(top + 1, min(neck_y, top + height_px - 2))
    hip_y = max(neck_y + 1, min(hip_y, bottom - 2))
    shoulder_y = neck_y + int(round((hip_y - neck_y) * 0.18))

    # --- Head / body core widths. ---
    head_band = mask[top : top + max(2, int(height_px * 0.25))]
    head_span = 0
    for row in head_band:
        runs = _runs(row)
        if runs:
            head_span = max(head_span, max(b - a for a, b in runs))
    head_half = max(1.5, head_span / 2.0)
    core_half = max(2.0, min(width_px * 0.26, head_half + 1.0))

    rig_probe = SpriteRig(
        width=rgba.width,
        height=rgba.height,
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        cx=cx,
        ground=bottom,
        neck_y=neck_y,
        hip_y=hip_y,
        shoulder_y=shoulder_y,
        archetype="humanoid",
        core_half=core_half,
        head_half=head_half,
        mask=mask,
    )

    # --- Archetype: look for balanced lateral masses above the hip (wings). ---
    ys, xs = np.mgrid[0 : rgba.height, 0 : rgba.width]
    ny = np.clip((ys - top) / float(height_px), 0.0, 1.0)
    lateral = _lateral_weight(rig_probe, xs)
    upper = lateral * np.clip((0.80 - ny) / 0.80, 0.0, 1.0) * mask
    left_mass = float(upper[:, : int(cx)].sum())
    right_mass = float(upper[:, int(cx) :].sum())
    total_mass = left_mass + right_mass
    balanced = total_mass > 0 and min(left_mass, right_mass) / max(1.0, max(left_mass, right_mass)) > 0.42
    substantial = total_mass > width_px * height_px * 0.03
    lateral_rows = int(np.count_nonzero(upper.sum(axis=1) > 0.5))
    wing_extent = lateral_rows / float(height_px)
    aspect = width_px / float(height_px)
    strong_wings = balanced and substantial and wing_extent >= 0.35 and aspect >= 0.88

    # Quadrupeds (side-view animals) tend to show three or more separate leg
    # columns near the ground, while upright characters show two.
    foot_runs = [len(_runs(mask[bottom - k])) for k in range(2, min(12, height_px))]
    quad_feet = bool(foot_runs) and float(np.median(foot_runs)) >= 3.0

    if archetype_hint == "winged":
        archetype: Archetype = "winged"
    elif archetype_hint == "quadruped":
        archetype = "quadruped"
    elif archetype_hint == "blob":
        archetype = "blob"
    elif archetype_hint == "humanoid":
        # A heavily winged "humanoid" (for example a winged knight) still
        # animates better as a winged rig.
        archetype = "winged" if strong_wings else "humanoid"
    elif strong_wings or (aspect >= 1.08 and balanced and substantial and wing_extent >= 0.20):
        archetype = "winged"
    elif aspect >= 1.15 or quad_feet:
        archetype = "quadruped"
    elif height_px >= width_px * 1.10:
        archetype = "humanoid"
    else:
        archetype = "blob"

    return SpriteRig(
        width=rgba.width,
        height=rgba.height,
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        cx=cx,
        ground=bottom,
        neck_y=neck_y,
        hip_y=hip_y,
        shoulder_y=shoulder_y,
        archetype=archetype,
        core_half=core_half,
        head_half=head_half,
        mask=mask,
    )


# ---------------------------------------------------------------------------
# Rig-space weights
# ---------------------------------------------------------------------------


def _norm_y(rig: SpriteRig, ys: np.ndarray) -> np.ndarray:
    return np.clip((ys - rig.top) / float(rig.height_px), 0.0, 1.0)


def _lateral_weight(rig: SpriteRig, xs: np.ndarray) -> np.ndarray:
    outer = max(1.0, rig.width_px / 2.0 - rig.core_half)
    return np.clip((np.abs(xs - rig.cx) - rig.core_half) / outer, 0.0, 1.0)


def _head_weight(rig: SpriteRig, ny: np.ndarray) -> np.ndarray:
    neck_ny = (rig.neck_y - rig.top) / float(rig.height_px)
    return _smoothstep((neck_ny + 0.02 - ny) / 0.12)


def _torso_weight(rig: SpriteRig, ny: np.ndarray) -> np.ndarray:
    neck_ny = (rig.neck_y - rig.top) / float(rig.height_px)
    hip_ny = (rig.hip_y - rig.top) / float(rig.height_px)
    rise = _smoothstep((ny - neck_ny + 0.06) / 0.12)
    fall = _smoothstep((hip_ny + 0.04 - ny) / 0.12)
    return rise * fall


def _leg_weight(rig: SpriteRig, ny: np.ndarray) -> np.ndarray:
    hip_ny = (rig.hip_y - rig.top) / float(rig.height_px)
    return _smoothstep((ny - hip_ny) / max(0.05, 1.0 - hip_ny))


def _wing_weight(rig: SpriteRig, xs: np.ndarray, ny: np.ndarray) -> np.ndarray:
    return _lateral_weight(rig, xs) ** 1.25 * np.clip((0.78 - ny) / 0.78, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Warp primitives
# ---------------------------------------------------------------------------


def _warp(arr: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Backwards-map every destination pixel; nearest-neighbour keeps pixels crisp.

    Samples that fall outside the source canvas become transparent instead of
    clamping to the edge.  Clamping used to smear the bottom row along the
    ground, which kept jumps visually glued to the floor.
    """
    h, w = arr.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    src_y = np.rint(ys - dy).astype(np.int64)
    src_x = np.rint(xs - dx).astype(np.int64)
    valid = (src_y >= 0) & (src_y < h) & (src_x >= 0) & (src_x < w)
    out = np.zeros_like(arr)
    out[valid] = arr[src_y[valid], src_x[valid]]
    return out


def _scale_about(
    rig: SpriteRig,
    ys: np.ndarray,
    xs: np.ndarray,
    scale_y: float,
    scale_x: float,
    y_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Displacement that squashes/stretches around the ground anchor and centre."""
    sy = rig.ground - (rig.ground - ys) / max(0.2, scale_y)
    sx = rig.cx + (xs - rig.cx) / max(0.2, scale_x)
    return xs - sx, ys - sy + y_offset


def _track(t: float, keys: Sequence[tuple[float, ...]]) -> tuple[float, ...]:
    """Smoothstep interpolation through (t, value...) keyframes."""
    if not keys:
        return (0.0,)
    if t <= keys[0][0]:
        return tuple(keys[0][1:])
    for k0, k1 in zip(keys, keys[1:], strict=False):
        if t <= k1[0]:
            span = max(1e-6, k1[0] - k0[0])
            u = (t - k0[0]) / span
            u = u * u * (3.0 - 2.0 * u)
            return tuple(a + (b - a) * u for a, b in zip(k0[1:], k1[1:], strict=False))
    return tuple(keys[-1][1:])


# ---------------------------------------------------------------------------
# Loop motions
# ---------------------------------------------------------------------------


def _biped_idle(rig: SpriteRig, ys: np.ndarray, xs: np.ndarray, ny: np.ndarray, phase: float, bob_px: float):
    leg = _leg_weight(rig, ny)
    head = _head_weight(rig, ny)
    torso = _torso_weight(rig, ny)
    lateral = _lateral_weight(rig, xs)

    dy = -bob_px * math.sin(phase) * (1.0 - leg * 0.85)
    dx = np.zeros_like(ys)

    # Chest expansion: upper torso widens by a pixel on the inhale.
    chest = _smoothstep((ny - (rig.shoulder_y - rig.top) / rig.height_px) / 0.05) * torso
    inhale = 0.5 + 0.5 * math.sin(phase)
    dx += np.sign(xs - rig.cx) * 0.5 * chest * inhale
    # Head lags the body slightly, arms drift.
    dy += -0.35 * math.sin(phase + 0.6) * head
    dy += 0.30 * math.sin(phase + 2.2) * lateral * torso
    return dx, dy


def _biped_walk(
    rig: SpriteRig,
    ys: np.ndarray,
    xs: np.ndarray,
    ny: np.ndarray,
    phase: float,
    stride_px: float,
    run: bool,
) -> tuple[np.ndarray, np.ndarray]:
    leg = _leg_weight(rig, ny)
    head = _head_weight(rig, ny)
    torso = _torso_weight(rig, ny)
    lateral = _lateral_weight(rig, xs)

    side_phase = np.where(xs >= rig.cx, 0.0, math.pi)
    leg_phase = phase + side_phase
    swing = np.sin(leg_phase)

    stride = stride_px * (1.65 if run else 1.0)
    lift = (2.0 if run else 1.0) * np.maximum(0.0, swing)

    dx = stride * swing * leg
    dy = -lift * leg

    # Two body bobs per cycle; feet stay closer to the ground than the torso.
    bob_amp = 1.8 if run else 0.9
    bob = bob_amp * (0.5 - 0.5 * math.cos(2.0 * phase))
    dy += bob * (1.0 - leg * 0.8)

    # Sway and forward lean.
    dx += (1.1 if run else 0.55) * math.sin(phase) * (1.0 - ny) * 0.8
    dx += (1.8 if run else 0.5) * (1.0 - ny) ** 1.25

    # Head counter-bob, arms swing against the same-side leg.
    dy += -0.45 * math.sin(phase + 0.7) * head
    arm = lateral * torso
    dx += 0.55 * np.sin(phase + side_phase) * arm * (1.0 if run else 0.6)
    dy += -0.35 * np.sin(phase + side_phase + math.pi) * arm

    if run:
        # Airborne lift on the two passing poses.
        flight = max(0.0, math.sin(2.0 * phase + math.pi / 2.0))
        dy += -1.1 * flight * (1.0 - leg * 0.6)
    return dx, dy


def _biped_loop(
    rig: SpriteRig,
    action: str,
    ys: np.ndarray,
    xs: np.ndarray,
    ny: np.ndarray,
    phase: float,
    params: dict[str, float],
):
    if action == "crouch":
        scale = 0.80 if rig.archetype == "humanoid" else 0.86
        dx, dy = _scale_about(rig, ys, xs, scale, 1.0 / math.sqrt(scale))
        dy += -0.35 * math.sin(phase) * (1.0 - ny)
        return dx, dy
    if action in ("walk", "run"):
        return _biped_walk(rig, ys, xs, ny, phase, params.get("stride", 2.0), run=action == "run")
    if action == "afk":
        dx, dy = _biped_idle(rig, ys, xs, ny, phase, params.get("bob", 1.0))
        dx += 0.9 * math.sin(phase) * (1.0 - ny)
        dy += 0.45 * (1.0 - ny)
        return dx, dy
    return _biped_idle(rig, ys, xs, ny, phase, params.get("bob", 1.0))


def detect_leg_columns(rig: SpriteRig, max_legs: int = 4) -> list[float]:
    """X centres of the leg columns visible near the ground, left to right.

    A side-view quadruped exposes up to four columns at the feet.  The row with
    the most separated runs in the bottom fifth of the silhouette is the best
    estimate; the body-centre split is only a fallback.
    """
    if rig.bottom <= rig.top:
        return []
    band = max(4, int(rig.height_px * 0.22))
    scan_top = max(rig.top, rig.bottom - band)
    best: list[tuple[int, int]] = []
    for y in range(scan_top, rig.bottom):
        runs = [(a, b) for a, b in _runs(rig.mask[y]) if b - a >= 2]
        if len(runs) > len(best):
            best = runs
    if len(best) > max_legs:
        widest = sorted(best, key=lambda run: run[1] - run[0], reverse=True)[:max_legs]
        best = sorted(widest)
    if len(best) >= 2:
        return [(a + b - 1) / 2.0 for a, b in best]
    return [rig.left + rig.width_px * 0.30, rig.left + rig.width_px * 0.70]


def _leg_phase_map(rig: SpriteRig, xs: np.ndarray, action: str) -> np.ndarray:
    """Per-pixel phase offset so each detected leg steps on its own beat."""
    centres = detect_leg_columns(rig)
    if len(centres) < 2:
        return np.zeros_like(xs)
    if len(centres) == 2 or action == "run":
        # Two legs (or a trot): alternating diagonal pairs.
        offsets = (0.0, math.pi)
    else:
        # Four-beat lateral walk: each leg a quarter cycle behind the last.
        offsets = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
    phases = np.asarray([offsets[i % len(offsets)] for i in range(len(centres))])
    nearest = np.argmin(np.abs(xs[..., None] - np.asarray(centres)), axis=-1)
    return phases[nearest]


def _quadruped_loop(
    rig: SpriteRig,
    action: str,
    ys: np.ndarray,
    xs: np.ndarray,
    ny: np.ndarray,
    phase: float,
    params: dict[str, float],
):
    """Side-view gait: each detected leg column gets its own phase."""
    leg = _leg_weight(rig, ny)
    head = _head_weight(rig, ny)

    if action == "crouch":
        dx, dy = _scale_about(rig, ys, xs, 0.84, 1.06)
        dy += -0.35 * math.sin(phase) * (1.0 - ny)
        return dx, dy

    if action in ("walk", "run"):
        run = action == "run"
        stride = params.get("stride", 2.0) * (1.6 if run else 1.0)
        swing = np.sin(phase + _leg_phase_map(rig, xs, action))
        dx = stride * swing * leg

        lift = np.maximum(0.0, swing)
        dy = -lift * (1.7 if run else 1.0) * leg

        bob_amp = 1.5 if run else 0.75
        dy += bob_amp * (0.5 - 0.5 * math.cos(2.0 * phase)) * (1.0 - leg * 0.75)
        dy += -0.35 * math.sin(2.0 * phase + 0.5) * head
        dx += (1.4 if run else 0.4) * (1.0 - ny) ** 1.2
        if run:
            flight = max(0.0, math.sin(2.0 * phase + math.pi / 2.0))
            dy += -1.1 * flight * (1.0 - leg * 0.5)
        return dx, dy

    # Idle / AFK: the biped breathing rig reads fine on a horizontal body.
    dx, dy = _biped_idle(rig, ys, xs, ny, phase, params.get("bob", 0.8))
    if action == "afk":
        dx += 0.7 * math.sin(phase) * (1.0 - ny)
        dy += 0.35 * (1.0 - ny)
    return dx, dy


def _winged_loop(
    rig: SpriteRig,
    action: str,
    ys: np.ndarray,
    xs: np.ndarray,
    ny: np.ndarray,
    phase: float,
    params: dict[str, float],
):
    wing = _wing_weight(rig, xs, ny)
    head = _head_weight(rig, ny)
    leg = _leg_weight(rig, ny)
    dx = np.zeros_like(ys)

    if action == "crouch":
        dx, dy = _scale_about(rig, ys, xs, 0.82, 1.0 / math.sqrt(0.82))
        dy += 1.7 * wing
        return dx, dy
    if action == "afk":
        flap = 0.65 * math.sin(phase)
        bob = -0.45 * math.sin(phase + math.pi / 2.0)
        lean = 0.35 * math.sin(phase * 0.5)
    elif action == "walk":
        flap = 2.2 * math.sin(phase)
        bob = -0.9 * math.sin(phase + math.pi / 2.0)
        lean = 0.5
    elif action == "run":
        flap = 3.1 * math.sin(phase)
        bob = -1.35 * math.sin(phase + math.pi / 2.0)
        lean = 1.15
    else:
        flap = 1.25 * math.sin(phase)
        bob = -0.55 * math.sin(phase + math.pi / 2.0)
        lean = 0.0

    dy = flap * wing + bob * (1.0 - wing * 0.55)
    dx += lean * (1.0 - ny) ** 1.2
    dy += -0.35 * math.sin(phase + 0.7) * head
    # Tuck the feet during locomotion; a resting creature lets them hang.
    if action in ("walk", "run"):
        dy += -1.0 * leg * (1.0 - wing)
    return dx, dy


def _blob_loop(
    rig: SpriteRig,
    action: str,
    ys: np.ndarray,
    xs: np.ndarray,
    ny: np.ndarray,
    phase: float,
    frame: int,
    num_frames: int,
    params: dict[str, float],
):
    if action == "crouch":
        return _scale_about(rig, ys, xs, 0.74, 1.12)
    if action in ("walk", "run"):
        hops = 2
        u = (frame * hops / max(1, num_frames)) % 1.0
        height = 4.0 if action == "run" else 2.5
        y_off, scale = _track(
            u,
            [
                (0.00, 0.0, 0.84),
                (0.10, 0.0, 0.90),
                (0.30, -height, 1.09),
                (0.50, -height * 1.05, 1.04),
                (0.70, -height * 0.35, 1.08),
                (0.82, 0.0, 0.80),
                (0.94, 0.0, 1.04),
                (1.00, 0.0, 0.86),
            ],
        )
        scale_x = 1.0 / math.sqrt(scale) if scale > 0 else 1.0
        dx, dy = _scale_about(rig, ys, xs, scale, scale_x, y_offset=y_off)
        dx += (1.2 if action == "run" else 0.5) * ny
        return dx, dy

    # Idle / AFK: vertical squash-and-stretch plus a lazy side-to-side sway.
    depth = 0.055 if action == "afk" else 0.035
    pulse = math.sin(phase)
    scale = 1.0 + depth * pulse
    dx, dy = _scale_about(rig, ys, xs, scale, 1.0 / math.sqrt(scale))
    if action == "afk":
        dx += 0.8 * math.sin(phase) * (1.0 - ny)
    return dx, dy


# ---------------------------------------------------------------------------
# One-shot motions
# ---------------------------------------------------------------------------


def _oneshot_motion(
    rig: SpriteRig,
    action: str,
    t: float,
    ys: np.ndarray,
    xs: np.ndarray,
    ny: np.ndarray,
    frame: int,
    num_frames: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return dx, dy, arc_strength, flash_strength for a one-shot action."""
    dx = np.zeros_like(ys)
    dy = np.zeros_like(ys)
    arc = 0.0
    flash = 0.0
    leg = _leg_weight(rig, ny)
    upper = (1.0 - leg) ** 1.15

    if action == "jump":
        y_off, scale = _track(
            t,
            [
                (0.00, 0.0, 1.00),
                (0.12, 1.0, 0.84),
                (0.26, -6.5, 1.10),
                (0.48, -10.0, 1.04),
                (0.64, -7.0, 1.06),
                (0.78, 0.0, 1.12),
                (0.87, 0.0, 0.78),
                (0.95, 0.0, 1.05),
                (1.00, 0.0, 1.00),
            ],
        )
        scale_x = 1.0 / math.sqrt(max(0.2, scale))
        dx, dy = _scale_about(rig, ys, xs, scale, scale_x, y_offset=y_off)
        # Tuck the legs during flight, and let wings beat once.
        airborne = 1.0 if y_off < -1.0 else 0.0
        dy += -1.6 * leg * airborne
        if rig.archetype == "winged":
            wing = _wing_weight(rig, xs, ny)
            dy += 1.6 * math.sin(t * math.pi * 2.0) * wing
        return dx, dy, 0.0, 0.0

    if action == "attack":
        shift, lean, scale, arc = _track(
            t,
            [
                (0.00, 0.0, 0.0, 1.00, 0.0),
                (0.14, -2.0, -0.5, 0.98, 0.0),
                (0.30, -3.0, -1.0, 0.96, 0.0),
                (0.46, 4.0, 2.0, 1.02, 0.6),
                (0.56, 5.0, 3.0, 1.03, 1.0),
                (0.70, 3.0, 1.6, 1.00, 0.55),
                (0.85, 1.0, 0.5, 1.00, 0.15),
                (1.00, 0.0, 0.0, 1.00, 0.0),
            ],
        )
        dx += (shift * 0.55 + lean) * upper
        dy += -0.35 * lean * upper
        # The lunge also squashes the stance a touch.
        sdx, sdy = _scale_about(rig, ys, xs, scale, 1.0 / math.sqrt(max(0.2, scale)))
        dx += sdx
        dy += sdy
        if rig.archetype == "winged":
            wing = _wing_weight(rig, xs, ny)
            dy += 1.1 * arc * wing
            # Pull the wings in at the impact so the strike effect has room
            # to read even when the sprite fills the canvas.
            fold = 0.08 * arc
            sx = rig.cx + (xs - rig.cx) / max(0.5, 1.0 - fold)
            dx += xs - sx
        return dx, dy, arc, 0.0

    if action == "hurt":
        flash = 1.0 if frame == 0 else 0.0
        recoil, lean = _track(
            t,
            [(0.00, 0.0, 0.0), (0.25, -2.6, -1.2), (0.50, 1.1, 0.5), (0.75, -0.7, 0.2), (1.00, 0.0, 0.0)],
        )
        dx += (recoil * 0.6 + lean) * upper
        dy += -0.4 * abs(lean) * upper
        dy += 0.6 * math.sin(t * math.pi * 4.0) * (1.0 - t) * (1.0 - leg)
        return dx, dy, 0.0, flash

    if action == "death":
        back, scale, shear = _track(
            t,
            [
                (0.00, 0.0, 1.00, 0.0),
                (0.10, -2.0, 0.97, 0.15),
                (0.28, -1.0, 0.88, 0.35),
                (0.46, -2.0, 0.70, 0.70),
                (0.64, -3.0, 0.50, 1.10),
                (0.82, -4.0, 0.34, 1.55),
                (1.00, -4.0, 0.26, 1.90),
            ],
        )
        scale_x = 1.0 / math.sqrt(max(0.2, scale)) * (1.0 + 0.08 * (1.0 - scale))
        dx, dy = _scale_about(rig, ys, xs, scale, scale_x)
        dx += back * (1.0 - ny) - shear * (1.0 - ny) ** 1.1
        if rig.archetype == "winged":
            dx += 0.8 * _wing_weight(rig, xs, ny) * t
        return dx, dy, 0.0, 0.0

    return dx, dy, 0.0, 0.0


# ---------------------------------------------------------------------------
# Palette-aware garnish
# ---------------------------------------------------------------------------


def _palette_colors(palette_colors: Sequence[str] | np.ndarray | None) -> list[tuple[int, int, int]]:
    if palette_colors is None:
        return [(255, 250, 200), (200, 230, 255), (120, 120, 120), (20, 20, 30)]
    pal = palette_colors if isinstance(palette_colors, np.ndarray) else parse_palette(palette_colors)
    if len(pal) == 0:
        return [(255, 250, 200), (200, 230, 255), (120, 120, 120), (20, 20, 30)]
    lum = pal[:, 0].astype(float) * 0.2126 + pal[:, 1] * 0.7152 + pal[:, 2] * 0.0722
    order = np.argsort(lum)[::-1]
    bright = [tuple(int(v) for v in pal[i]) for i in order[:2]]
    mid = tuple(int(v) for v in pal[order[len(order) // 2]])
    dark = tuple(int(v) for v in pal[order[-1]])
    return [*bright, mid, dark]


def _plot(arr: np.ndarray, x: float, y: float, color: Sequence[int], alpha: int = 255) -> None:
    h, w = arr.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    if 0 <= xi < w and 0 <= yi < h:
        arr[yi, xi] = [*color[:3], alpha]


def _crescent(arr: np.ndarray, rig: SpriteRig, strength: float, colors: list[tuple[int, int, int]]) -> None:
    """A curved slash trailing from the leading edge."""
    if strength <= 0.02:
        return
    reach = max(3.0, rig.height_px * 0.42) * strength
    # Sprites that fill the canvas have no outside margin; draw the slash
    # along the inside of the leading edge instead of clipping it away.
    has_margin = (rig.width - 1 - rig.right) >= 4
    if has_margin:
        tip_x = min(rig.width - 2.0, rig.right + reach * 0.55)
    else:
        tip_x = rig.width - 2.0
        reach = min(reach, max(4.0, rig.width * 0.30))
    cy = (rig.top + rig.bottom) / 2.0
    steps = max(6, int(12 * strength))
    primary = colors[0]
    trail = colors[1]
    edge = colors[3]
    for i in range(steps):
        u = i / max(1, steps - 1)
        angle = math.radians(-78.0 + 156.0 * u)
        x = tip_x - math.cos(angle) * reach * (0.25 if not has_margin else 0.35)
        y = cy + math.sin(angle) * reach
        _plot(arr, x, y, primary)
        _plot(arr, x - 1, y, trail)
        _plot(arr, x - 2, y, edge)
    # Bright leading tip.
    _plot(arr, tip_x, cy, primary)
    _plot(arr, tip_x - 1, cy, trail)


def _shock_ring(arr: np.ndarray, rig: SpriteRig, strength: float, colors: list[tuple[int, int, int]]) -> None:
    if strength <= 0.02:
        return
    cx = rig.cx + (rig.right - rig.left) * 0.35
    cy = rig.top + (rig.bottom - rig.top) * 0.55
    radius = max(3.0, rig.height_px * 0.35) * (0.7 + 0.3 * strength)
    steps = max(8, int(16 * strength))
    for i in range(steps):
        angle = 2.0 * math.pi * i / steps
        _plot(arr, cx + math.cos(angle) * radius, cy + math.sin(angle) * radius * 0.75, colors[0])
        _plot(arr, cx + math.cos(angle) * (radius + 1), cy + math.sin(angle) * (radius + 1) * 0.75, colors[1])


def _wind_streaks(arr: np.ndarray, rig: SpriteRig, strength: float, colors: list[tuple[int, int, int]]) -> None:
    if strength <= 0.02:
        return
    cy = (rig.top + rig.bottom) / 2.0
    length = max(3, int(rig.width_px * 0.35 * strength))
    for k, dy in enumerate((-rig.height_px * 0.18, 0.0, rig.height_px * 0.18)):
        y = cy + dy
        for i in range(length):
            _plot(arr, rig.right + 1 + i, y, colors[0] if k == 1 else colors[1])


def _impact_star(arr: np.ndarray, x: float, y: float, strength: float, colors: list[tuple[int, int, int]]) -> None:
    if strength <= 0.02:
        return
    length = max(2, int(round(2.5 * strength)))
    for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
        for i in range(1, length + 1):
            color = colors[0] if i == 1 else colors[1]
            if i == length:
                color = colors[3]
            _plot(arr, x + ddx * i, y + ddy * i, color)


def _leading_edge_flash(arr: np.ndarray, rig: SpriteRig, colors: list[tuple[int, int, int]]) -> None:
    """Light up the leading silhouette rim for one impact frame."""
    opaque = arr[:, :, 3] > 0
    interior = opaque.copy()
    interior[1:, :] &= opaque[:-1, :]
    interior[:-1, :] &= opaque[1:, :]
    interior[:, 1:] &= opaque[:, :-1]
    interior[:, :-1] &= opaque[:, 1:]
    edge = opaque & ~interior
    edge[:, : max(0, int(rig.cx) - 2)] = False
    arr[edge, :3] = colors[0]
    arr[edge, 3] = 255


def _dust(arr: np.ndarray, rig: SpriteRig, t: float, colors: list[tuple[int, int, int]]) -> None:
    if t < 0.55:
        return
    strength = (t - 0.55) / 0.45
    cy = rig.ground - 1
    spread = max(2, int(rig.width_px * 0.45 * strength))
    for i, dx in enumerate(range(-spread, spread + 1, max(1, spread // 3))):
        _plot(arr, rig.cx + dx, cy - (i % 2), colors[1] if i % 2 else colors[2])


# ---------------------------------------------------------------------------
# Frame rendering
# ---------------------------------------------------------------------------


def _render_frames(
    base_img: Image.Image,
    action: ActionType,
    num_frames: int,
    palette_colors: Sequence[str] | np.ndarray | None,
    params: dict[str, float],
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> list[Image.Image]:
    num_frames = max(1, int(num_frames))
    if action not in ACTION_SPECS:
        raise ValueError(f"unknown action {action!r}; expected one of {', '.join(ALL_ACTIONS)}")

    rgba = base_img.convert("RGBA")
    if canvas_size and canvas_size > 0:
        # Shared action canvas: feet sit on one fixed pivot with room around the
        # body for jumps, lunges and weapon arcs.  All actions use the same
        # canvas, so frames are never trimmed or re-centred individually.
        side = int(canvas_size)
        px, py = pivot if pivot is not None else (0.5, 0.78)
        canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        ox = int(round(px * side - rgba.width / 2.0))
        oy = int(round(py * side - rgba.height))
        ox = max(0, min(ox, side - rgba.width))
        oy = max(0, min(oy, side - rgba.height))
        canvas.paste(rgba, (ox, oy), rgba)
        rgba = canvas
    arr = np.array(rgba)
    if rgba.width == 0 or rgba.height == 0 or not np.any(arr[:, :, 3]):
        return [Image.new("RGBA", rgba.size, (0, 0, 0, 0)) for _ in range(num_frames)]

    rig = analyze_sprite(rgba, archetype_hint=archetype_hint)
    h, w = arr.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    ny = _norm_y(rig, ys)
    colors = _palette_colors(palette_colors)
    loop = action in LOOPING_ACTIONS
    frames: list[Image.Image] = []

    for i in range(num_frames):
        phase = 2.0 * math.pi * i / num_frames
        t = i / (num_frames - 1) if num_frames > 1 else 0.0

        flash = 0.0
        arc = 0.0
        if loop:
            if rig.archetype == "winged":
                dx, dy = _winged_loop(rig, action, ys, xs, ny, phase, params)
            elif rig.archetype == "quadruped":
                dx, dy = _quadruped_loop(rig, action, ys, xs, ny, phase, params)
            elif rig.archetype == "blob":
                dx, dy = _blob_loop(rig, action, ys, xs, ny, phase, i, num_frames, params)
            else:
                dx, dy = _biped_loop(rig, action, ys, xs, ny, phase, params)
        else:
            dx, dy, arc, flash = _oneshot_motion(rig, action, t, ys, xs, ny, i, num_frames)

        warped = _warp(arr, dx, dy)

        if action == "attack" and arc > 0.02:
            if rig.archetype == "blob":
                _shock_ring(warped, rig, arc, colors)
            else:
                _crescent(warped, rig, arc, colors)
                if arc > 0.85:
                    _leading_edge_flash(warped, rig, colors)
                if rig.archetype == "winged" and arc > 0.75:
                    _wind_streaks(warped, rig, arc * 0.8, colors)
                if arc > 0.75:
                    star_x = min(rig.width - 2.0, max(rig.left + 1.0, rig.right - 1.0))
                    _impact_star(warped, star_x, (rig.top + rig.bottom) / 2.0, arc, colors)

        if action == "hurt":
            if flash > 0.5:
                opaque = warped[:, :, 3] > 0
                warped[opaque, :3] = 250 if palette_colors is None else colors[0][:3]
                warped[opaque, 3] = 255
            elif i == 1:
                _impact_star(warped, rig.right - 1, (rig.top + rig.bottom) / 2.0, 0.8, colors)

        if action == "death":
            _dust(warped, rig, t, colors)

        frame = Image.fromarray(warped, mode="RGBA")
        if palette_colors is not None and len(palette_colors):
            frame = snap_to_palette(frame, palette_colors)
        frames.append(frame)

    return frames


# ---------------------------------------------------------------------------
# Public per-action helpers (stable API)
# ---------------------------------------------------------------------------


def animate_idle(
    base_img: Image.Image,
    num_frames: int = 6,
    bob_px: int = 1,
    palette_colors: np.ndarray | None = None,
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> list[Image.Image]:
    """Breathing idle loop with a chest rise, gentle bob and head lag."""
    return _render_frames(
        base_img,
        "idle",
        num_frames,
        palette_colors,
        {"bob": float(bob_px)},
        archetype_hint=archetype_hint,
        canvas_size=canvas_size,
        pivot=pivot,
    )


def animate_afk(
    base_img: Image.Image,
    num_frames: int = 16,
    palette_colors: np.ndarray | None = None,
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> list[Image.Image]:
    """Slow, relaxed away-from-keyboard sway."""
    return _render_frames(
        base_img,
        "afk",
        num_frames,
        palette_colors,
        {"bob": 1.0},
        archetype_hint=archetype_hint,
        canvas_size=canvas_size,
        pivot=pivot,
    )


def animate_walk(
    base_img: Image.Image,
    num_frames: int = 8,
    stride_px: int = 2,
    palette_colors: np.ndarray | None = None,
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> list[Image.Image]:
    """Alternating stride with contact bobs, arm swing and a planted foot feel."""
    return _render_frames(
        base_img,
        "walk",
        num_frames,
        palette_colors,
        {"stride": float(stride_px)},
        archetype_hint=archetype_hint,
        canvas_size=canvas_size,
        pivot=pivot,
    )


def animate_run(
    base_img: Image.Image,
    num_frames: int = 8,
    stride_px: int = 3,
    palette_colors: np.ndarray | None = None,
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> list[Image.Image]:
    """Fast run with forward lean, larger stride and airborne frames."""
    return _render_frames(
        base_img,
        "run",
        num_frames,
        palette_colors,
        {"stride": float(stride_px)},
        archetype_hint=archetype_hint,
        canvas_size=canvas_size,
        pivot=pivot,
    )


def animate_crouch(
    base_img: Image.Image,
    num_frames: int = 6,
    palette_colors: np.ndarray | None = None,
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> list[Image.Image]:
    """Compressed crouched stance with subtle breathing."""
    return _render_frames(
        base_img,
        "crouch",
        num_frames,
        palette_colors,
        {},
        archetype_hint=archetype_hint,
        canvas_size=canvas_size,
        pivot=pivot,
    )


def animate_jump(
    base_img: Image.Image,
    num_frames: int = 10,
    palette_colors: np.ndarray | None = None,
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> list[Image.Image]:
    """Full jump arc: anticipation, launch, apex, fall, landing squash and recovery."""
    return _render_frames(
        base_img,
        "jump",
        num_frames,
        palette_colors,
        {},
        archetype_hint=archetype_hint,
        canvas_size=canvas_size,
        pivot=pivot,
    )


def animate_attack(
    base_img: Image.Image,
    num_frames: int = 6,
    palette_colors: np.ndarray | None = None,
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> list[Image.Image]:
    """Combat strike with anticipation, lunge, palette-locked slash arc and recovery."""
    return _render_frames(
        base_img,
        "attack",
        num_frames,
        palette_colors,
        {},
        archetype_hint=archetype_hint,
        canvas_size=canvas_size,
        pivot=pivot,
    )


def animate_hurt(
    base_img: Image.Image,
    num_frames: int = 4,
    palette_colors: np.ndarray | None = None,
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> list[Image.Image]:
    """Hit flash, upper-body knockback, shake and settle."""
    return _render_frames(
        base_img,
        "hurt",
        num_frames,
        palette_colors,
        {},
        archetype_hint=archetype_hint,
        canvas_size=canvas_size,
        pivot=pivot,
    )


def animate_death(
    base_img: Image.Image,
    num_frames: int = 7,
    palette_colors: np.ndarray | None = None,
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> list[Image.Image]:
    """Stagger, buckle, shear sideways and settle into a flat corpse pose."""
    return _render_frames(
        base_img,
        "death",
        num_frames,
        palette_colors,
        {},
        archetype_hint=archetype_hint,
        canvas_size=canvas_size,
        pivot=pivot,
    )


_ANIMATORS = {
    "idle": animate_idle,
    "afk": animate_afk,
    "walk": animate_walk,
    "run": animate_run,
    "crouch": animate_crouch,
    "jump": animate_jump,
    "attack": animate_attack,
    "hurt": animate_hurt,
    "death": animate_death,
}


def generate_action_suite(
    base_img: Image.Image,
    actions: list[ActionType] | None = None,
    palette_colors: np.ndarray | None = None,
    archetype_hint: Archetype | None = None,
    canvas_size: int | None = None,
    pivot: tuple[float, float] | None = None,
) -> dict[str, list[Image.Image]]:
    """Generate the requested action states, using each action's recommended frame count."""
    target_actions = actions or list(ALL_ACTIONS)
    suite: dict[str, list[Image.Image]] = {}
    for action in target_actions:
        if action not in ACTION_SPECS:
            raise ValueError(f"unknown action {action!r}; expected one of {', '.join(ALL_ACTIONS)}")
        suite[action] = _ANIMATORS[action](
            base_img,
            num_frames=ACTION_SPECS[action].frames,
            palette_colors=palette_colors,
            archetype_hint=archetype_hint,
            canvas_size=canvas_size,
            pivot=pivot,
        )
    return suite


def unique_frame_count(frames: Sequence[Image.Image]) -> int:
    """Number of distinct frames; a cheap check that an action is not static."""
    return len({frame.tobytes() for frame in frames})


def action_events(action: str) -> tuple[tuple[int, str], ...]:
    """Gameplay events (frame index, name) for an action; empty for ambient actions."""
    return ACTION_EVENTS.get(action, ())  # type: ignore[arg-type]


_HINT_WORDS: dict[Archetype, frozenset[str]] = {
    "winged": frozenset(
        {
            "bat",
            "dragon",
            "harpy",
            "phoenix",
            "griffin",
            "fairy",
            "winged",
            "wings",
            "wing",
            "drake",
            "wyvern",
        }
    ),
    "quadruped": frozenset(
        {
            "fox",
            "wolf",
            "cat",
            "dog",
            "horse",
            "deer",
            "boar",
            "lizard",
            "tiger",
            "lion",
            "bear",
            "hound",
            "quadruped",
            "mount",
            "cow",
            "pig",
            "rabbit",
        }
    ),
    "blob": frozenset({"slime", "blob", "jelly", "ooze", "ghost", "spirit", "wisp", "pudding"}),
    "humanoid": frozenset(
        {
            "knight",
            "warrior",
            "hero",
            "wizard",
            "mage",
            "archer",
            "rogue",
            "orc",
            "golem",
            "skeleton",
            "zombie",
            "elf",
            "dwarf",
            "paladin",
            "soldier",
            "guard",
            "ninja",
            "samurai",
            "monk",
            "priest",
            "cleric",
            "ranger",
            "bard",
            "barbarian",
            "fighter",
            "villager",
            "blacksmith",
        }
    ),
}


def infer_archetype_hint(text: str) -> Archetype | None:
    """Map subject words to a rig archetype before falling back to silhouette analysis."""
    words = set(re.findall(r"[a-z0-9]+", text.lower())) if text else set()
    for archetype, keywords in _HINT_WORDS.items():
        if words & keywords:
            return archetype
    return None


def _resample_weights(weights: Sequence[float], frame_count: int) -> list[float]:
    if frame_count == len(weights):
        return list(weights)
    if frame_count <= 1 or not weights:
        return [1.0 for _ in range(max(1, frame_count))]
    last = len(weights) - 1
    indices = [round(index * last / (frame_count - 1)) for index in range(frame_count)]
    return [weights[index] for index in indices]


def action_timing_durations(action: str, frame_count: int, fps_override: int = 0) -> list[int]:
    """Per-frame durations for an arbitrary frame count (procedural or video)."""
    spec = ACTION_SPECS.get(action)  # type: ignore[arg-type]
    if spec is None:
        raise ValueError(f"unknown action {action!r}")
    fps = fps_override if fps_override and fps_override > 0 else spec.fps
    weights = _resample_weights(spec.weights or tuple(1.0 for _ in range(spec.frames)), frame_count)
    total = frame_count * 1000.0 / fps
    return [max(20, int(round(weight / sum(weights) * total))) for weight in weights]


def action_frame_durations(action: str, fps_override: int = 0) -> list[int]:
    """Per-frame GIF duration in milliseconds for an action at its tuned frame count."""
    spec = ACTION_SPECS.get(action)  # type: ignore[arg-type]
    if spec is None:
        raise ValueError(f"unknown action {action!r}")
    return action_timing_durations(action, spec.frames, fps_override)


def animation_events(action: str, frame_count: int) -> list[dict[str, Any]]:
    """Scale gameplay events onto a clip with a different frame count."""
    spec = ACTION_SPECS.get(action)  # type: ignore[arg-type]
    if spec is None:
        raise ValueError(f"unknown action {action!r}")
    if frame_count <= 1:
        return [{"frame": 0, "name": name} for _frame, name in ACTION_EVENTS.get(action, ())]
    last_spec = max(1, spec.frames - 1)
    return [
        {"frame": round(frame * (frame_count - 1) / last_spec), "name": name}
        for frame, name in ACTION_EVENTS.get(action, ())
    ]


def action_fps(action: str, fps_override: int = 0) -> float:
    spec = ACTION_SPECS.get(action)  # type: ignore[arg-type]
    if spec is None:
        raise ValueError(f"unknown action {action!r}")
    return float(fps_override if fps_override and fps_override > 0 else spec.fps)
