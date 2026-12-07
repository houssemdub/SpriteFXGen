"""Video-to-sprite post-processing.

Video diffusion produces soft, anti-aliased footage on an arbitrary background.
These pure functions turn that into game frames: key out the background, pixelize
on one shared grid, lock one foot pivot, remove one-frame speckle, choose a clean
loop segment and pick key poses.  No models, no randomness, no IO.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .animator import LOOPING_ACTIONS
from .normalize import get_bounding_box, k_centroid_downscale
from .palette import parse_palette, snap_to_palette


@dataclass(frozen=True)
class VideoResult:
    """Processed frames plus the metadata needed to rebuild and export them."""

    frames: list[Image.Image]
    action: str
    target_size: int
    pivot: tuple[float, float]
    loop: bool
    seam_difference: float
    key_poses: tuple[int, ...]
    source_frames: int
    key_color: tuple[int, int, int] | None


def _rgba(frame: Image.Image) -> Image.Image:
    return frame.convert("RGBA")


def _alpha(frame: Image.Image) -> np.ndarray:
    return np.array(_rgba(frame))[:, :, 3] > 0


def no_frames(size: int, count: int) -> list[Image.Image]:
    return [Image.new("RGBA", (size, size), (0, 0, 0, 0)) for _ in range(count)]


def key_out_background(
    frames: Sequence[Image.Image],
    key_color: tuple[int, int, int] = (255, 0, 255),
    tolerance: float = 24.0,
) -> list[Image.Image]:
    """Remove a flat key colour; preserve real alpha when the clip already has it."""
    key = np.asarray(key_color, dtype=np.float64)
    out: list[Image.Image] = []
    for frame in frames:
        rgba = _rgba(frame)
        arr = np.array(rgba)
        rgb = arr[:, :, :3].astype(np.float64)
        distance = np.sqrt(((rgb - key) ** 2).sum(axis=2))
        if np.all(arr[:, :, 3] == 255):
            keep = distance > tolerance
        else:
            keep = (distance > tolerance) & (arr[:, :, 3] > 0)
        arr[~keep] = 0
        out.append(Image.fromarray(arr, mode="RGBA"))
    return out


def union_bbox(frames: Sequence[Image.Image]) -> tuple[int, int, int, int] | None:
    boxes = [box for box in (get_bounding_box(frame) for frame in frames) if box is not None]
    if not boxes:
        return None
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def pixelize_frames(
    frames: Sequence[Image.Image],
    target_size: int = 64,
    palette_colors: Sequence[str] | np.ndarray | None = None,
    margin: int = 2,
) -> list[Image.Image]:
    """Crop to one shared square and downsample every frame on the same grid."""
    if not frames:
        return []
    bbox = union_bbox(frames)
    if bbox is None:
        return no_frames(target_size, len(frames))
    left, top, right, bottom = bbox
    width, height = right - left, bottom - top
    side = max(width, height) + 2 * margin
    cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
    box = (
        int(round(cx - side / 2.0)),
        int(round(cy - side / 2.0)),
        int(round(cx + side / 2.0)),
        int(round(cy + side / 2.0)),
    )
    out: list[Image.Image] = []
    for frame in frames:
        crop = _rgba(frame).crop(box)
        small = k_centroid_downscale(crop, target_size, target_size, palette_colors)
        if palette_colors is not None and len(palette_colors):
            small = snap_to_palette(small, palette_colors)
        out.append(small)
    return out


def _ground_and_foot_x(mask: np.ndarray) -> tuple[int, float] | None:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    ground = int(ys.max())
    band = mask[max(0, ground - max(1, mask.shape[0] // 12)) : ground + 1]
    by, bx = np.nonzero(band)
    foot_x = float(bx.mean()) if len(bx) else float(xs.mean())
    return ground, foot_x


def _shift(frame: Image.Image, dx: int, dy: int) -> Image.Image:
    if dx == 0 and dy == 0:
        return frame
    out = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    out.paste(frame, (dx, dy), frame)
    return out


def register_frames(
    frames: Sequence[Image.Image],
    pivot: tuple[float, float] = (0.5, 0.88),
) -> tuple[list[Image.Image], tuple[int, int]]:
    """Apply one global offset so the median foot pivot lands on ``pivot``.

    A single offset for the whole clip keeps intended vertical motion (jumps)
    while removing camera/registration drift.
    """
    if not frames:
        return [], (0, 0)
    w, h = frames[0].size
    grounds: list[int] = []
    feet: list[float] = []
    for frame in frames:
        info = _ground_and_foot_x(_alpha(frame))
        if info is not None:
            grounds.append(info[0])
            feet.append(info[1])
    if not grounds:
        return list(frames), (0, 0)

    target_x = pivot[0] * w
    target_y = pivot[1] * h
    dx = int(round(target_x - float(np.median(feet))))
    dy = int(round(target_y - float(np.median(grounds))))
    return [_shift(frame, dx, dy) for frame in frames], (dx, dy)


def _dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _neighbour_count(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(mask.astype(np.int16), 1)
    count = np.zeros((h, w), dtype=np.int16)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            count += padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
    return count


def remove_flicker(frames: Sequence[Image.Image]) -> list[Image.Image]:
    """Drop isolated single-frame speckles while keeping large fast limbs."""
    if len(frames) < 2:
        return list(frames)
    alphas = [_alpha(frame) for frame in frames]
    out: list[Image.Image] = []
    for index, frame in enumerate(frames):
        support = np.zeros_like(alphas[index])
        for neighbour in (index - 1, index + 1):
            if 0 <= neighbour < len(frames):
                support |= _dilate(alphas[neighbour])
        stray = alphas[index] & ~support & (_neighbour_count(alphas[index]) <= 1)
        if stray.any():
            arr = np.array(_rgba(frame))
            arr[stray] = 0
            frame = Image.fromarray(arr, mode="RGBA")
        out.append(frame)
    return out


def _frame_difference(a: Image.Image, b: Image.Image) -> float:
    arr_a = np.array(_rgba(a))
    arr_b = np.array(_rgba(b))
    alpha_diff = np.count_nonzero(arr_a[:, :, 3] != arr_b[:, :, 3])
    both = (arr_a[:, :, 3] > 0) & (arr_b[:, :, 3] > 0)
    if both.any():
        rgb_diff = np.abs(arr_a[:, :, :3][both].astype(np.int16) - arr_b[:, :, :3][both]).sum(axis=1)
        colour_diff = float(np.count_nonzero(rgb_diff > 30))
    else:
        colour_diff = 0.0
    total = arr_a.shape[0] * arr_a.shape[1]
    return (alpha_diff + colour_diff) / float(total)


def find_loop_segment(
    frames: Sequence[Image.Image],
    min_frames: int | None = None,
) -> tuple[int, int, float]:
    """Return (start, end, seam) for the most seamless full loop segment."""
    n = len(frames)
    if n < 2:
        return 0, max(0, n - 1), 0.0
    minimum = min_frames if min_frames is not None else max(2, n // 2)
    best: tuple[float, int, int] | None = None
    for start in range(n):
        for end in range(start + minimum - 1, n):
            if end <= start:
                continue
            seam = _frame_difference(frames[start], frames[end])
            candidate = (seam, start, end)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        return 0, n - 1, _frame_difference(frames[0], frames[-1])
    seam, start, end = best
    return start, end, seam


def _ground_rows(frames: Sequence[Image.Image]) -> list[int]:
    rows: list[int] = []
    for frame in frames:
        ys, _xs = np.nonzero(_alpha(frame))
        rows.append(int(ys.max()) if len(ys) else 0)
    return rows


def select_key_poses(frames: Sequence[Image.Image], action: str) -> tuple[int, ...]:
    """Contact/passing poses for locomotion; anticipation/strike/impact/recovery for attacks."""
    n = len(frames)
    if n <= 1:
        return tuple(range(n))
    if action in ("walk", "run", "afk", "idle"):
        rows = _ground_rows(frames)
        contacts = [i for i in range(1, n - 1) if rows[i] >= rows[i - 1] and rows[i] >= rows[i + 1]]
        passings = [i for i in range(1, n - 1) if rows[i] <= rows[i - 1] and rows[i] <= rows[i + 1]]
        poses = sorted(set(contacts[:4] + passings[:4]))
        if len(poses) < 4:
            poses = sorted(set(poses + [round(i * (n - 1) / 4) for i in range(5)]))
        return tuple(poses[:8])
    if action == "attack":
        return tuple(sorted({0, n // 3, (2 * n) // 3, n - 1}))
    return tuple(sorted({0, n // 2, n - 1}))


def process_video(
    frames: Sequence[Image.Image],
    action: str,
    target_size: int = 64,
    palette_colors: Sequence[str] | np.ndarray | None = None,
    key_color: tuple[int, int, int] | None = (255, 0, 255),
    tolerance: float = 24.0,
    pivot: tuple[float, float] = (0.5, 0.88),
    loop: bool | None = None,
) -> VideoResult:
    """Full video-to-sprite pipeline for one action clip."""
    source_count = len(frames)
    keyed = key_out_background(frames, key_color=key_color, tolerance=tolerance) if key_color else list(frames)
    small = pixelize_frames(keyed, target_size=target_size, palette_colors=palette_colors)
    registered, _offset = register_frames(small, pivot=pivot)
    cleaned = remove_flicker(registered)

    looping = action in LOOPING_ACTIONS if loop is None else loop
    seam = 0.0
    if looping and len(cleaned) >= 2:
        start, end, seam = find_loop_segment(cleaned)
        cleaned = cleaned[start : end + 1]

    return VideoResult(
        frames=cleaned,
        action=action,
        target_size=target_size,
        pivot=pivot,
        loop=looping,
        seam_difference=round(seam, 6),
        key_poses=select_key_poses(cleaned, action),
        source_frames=source_count,
        key_color=key_color,
    )


def palette_is_locked(frames: Sequence[Image.Image], palette_colors: Sequence[str]) -> bool:
    """True when every opaque pixel is exactly a master-palette colour."""
    palette = parse_palette(palette_colors)
    if len(palette) == 0:
        return True
    allowed = {tuple(int(v) for v in row) for row in palette}
    for frame in frames:
        arr = np.array(_rgba(frame))
        opaque = arr[arr[:, :, 3] > 0][:, :3]
        if any(tuple(int(v) for v in rgb) not in allowed for rgb in opaque):
            return False
    return True
