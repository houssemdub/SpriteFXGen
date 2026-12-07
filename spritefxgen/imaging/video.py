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
from PIL import Image, ImageFilter

from .animator import LOOPING_ACTIONS, analyze_sprite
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
    stability: float = 1.0
    stable_frames: int = 0
    trimmed: bool = False
    stability_scores: tuple[float, ...] = ()
    base_similarity: float = 1.0
    character_size: int = 0
    canvas_size: int = 0


class VideoQualityError(RuntimeError):
    """Raised when the model clip drifts so far that no usable segment remains."""


def _rgba(frame: Image.Image) -> Image.Image:
    return frame.convert("RGBA")


def _alpha(frame: Image.Image) -> np.ndarray:
    return np.array(_rgba(frame))[:, :, 3] > 0


def no_frames(size: int, count: int) -> list[Image.Image]:
    return [Image.new("RGBA", (size, size), (0, 0, 0, 0)) for _ in range(count)]


def dominant_palette(image: Image.Image, max_colors: int = 12) -> np.ndarray | None:
    """The most common opaque colours of the base sprite (identity anchor)."""
    arr = np.array(_rgba(image))
    pixels = arr[arr[:, :, 3] > 0][:, :3]
    if len(pixels) == 0:
        return None
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    order = np.argsort(counts)[::-1][: max(1, max_colors)]
    return colors[order]


def _despill_magenta(arr: np.ndarray, mask: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Remove magenta cast from foreground edges (red+blue in excess of green)."""
    red = arr[:, :, 0].astype(np.int16)
    green = arr[:, :, 1].astype(np.int16)
    blue = arr[:, :, 2].astype(np.int16)
    excess = np.maximum(0, np.minimum(red, blue) - green)
    arr[:, :, 0] = np.where(mask, np.clip(red - excess * strength, 0, 255), arr[:, :, 0])
    arr[:, :, 2] = np.where(mask, np.clip(blue - excess * strength, 0, 255), arr[:, :, 2])
    return arr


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
        if tuple(key_color) == (255, 0, 255):
            # The VAE leaves pink/magenta noise far from the exact key colour.
            # Reject the whole magenta hue family, not only RGB-close pixels.
            red = rgb[:, :, 0]
            green = rgb[:, :, 1]
            blue = rgb[:, :, 2]
            magenta_like = (red > green + 40) & (blue > green + 40)
            keep &= ~magenta_like
            arr = _despill_magenta(arr, keep, strength=0.5)
        arr[~keep] = 0
        out.append(Image.fromarray(arr, mode="RGBA"))
    return out


def _keep_large_components(mask: np.ndarray, ratio: float = 0.01) -> np.ndarray:
    """Drop faint edge noise so the foreground mask is the actual character."""
    labels, sizes = _label_components(mask)
    if len(sizes) <= 1:
        return mask
    largest = max(sizes[1:])
    keep = np.zeros_like(mask)
    for label, size in enumerate(sizes[1:], start=1):
        if size >= max(2, ratio * largest):
            keep |= labels == label
    return keep


def lock_background(
    frames: Sequence[Image.Image],
    reference_frames: int = 3,
    margin_ratio: float = 0.03,
) -> list[Image.Image]:
    """Lock a static foreground mask from the clean opening frames.

    A locked-camera video has a stationary character; this removes the pink
    background hallucinations that Wan produces after a few frames, while a
    margin keeps the walk cycle inside the mask.  Only large components are
    kept so faint edge noise cannot expand the crop to the whole frame.
    """
    if not frames:
        return []
    reference = min(max(1, reference_frames), len(frames))
    mask = np.zeros(_alpha(frames[0]).shape, dtype=bool)
    for frame in frames[:reference]:
        mask |= _keep_large_components(_alpha(frame))
    margin = max(1, int(round(min(mask.shape) * margin_ratio)))
    for _ in range(margin):
        mask = _dilate(mask)
    out: list[Image.Image] = []
    for frame in frames:
        arr = np.array(_rgba(frame))
        arr[~mask] = 0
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


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """4-connected labels (0 = background) and component sizes."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    sizes: list[int] = [0]
    current = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or labels[y, x]:
                continue
            current += 1
            stack = [(y, x)]
            labels[y, x] = current
            size = 0
            while stack:
                cy, cx = stack.pop()
                size += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = current
                        stack.append((ny, nx))
            sizes.append(size)
    return labels, sizes


def clean_alpha(frames: Sequence[Image.Image], keep_ratio: float = 0.02) -> list[Image.Image]:
    """Remove background blobs; keep components close to the largest one."""
    out: list[Image.Image] = []
    for frame in frames:
        arr = np.array(_rgba(frame))
        mask = arr[:, :, 3] > 0
        if not mask.any():
            out.append(frame)
            continue
        labels, sizes = _label_components(mask)
        largest = max(sizes[1:]) if len(sizes) > 1 else 0
        keep = np.zeros_like(mask)
        for label, size in enumerate(sizes[1:], start=1):
            if size >= max(2, keep_ratio * largest):
                keep |= labels == label
        arr[~keep] = 0
        out.append(Image.fromarray(arr, mode="RGBA"))
    return out


def stabilize_colors(
    frames: Sequence[Image.Image],
    reference_index: int = 0,
) -> list[Image.Image]:
    """Match each frame's colour mean/spread to the reference to reduce drift."""
    if len(frames) < 2:
        return list(frames)
    reference = np.array(_rgba(frames[reference_index]))
    ref_mask = reference[:, :, 3] > 0
    if not ref_mask.any():
        return list(frames)
    ref_pixels = reference[ref_mask][:, :3].astype(np.float64)
    ref_mean = ref_pixels.mean(axis=0)
    ref_std = np.maximum(ref_pixels.std(axis=0), 1.0)

    out: list[Image.Image] = []
    for index, frame in enumerate(frames):
        if index == reference_index:
            out.append(frame)
            continue
        arr = np.array(_rgba(frame))
        mask = arr[:, :, 3] > 0
        if not mask.any():
            out.append(frame)
            continue
        pixels = arr[mask][:, :3].astype(np.float64)
        mean = pixels.mean(axis=0)
        std = np.maximum(pixels.std(axis=0), 1.0)
        corrected = (pixels - mean) * (ref_std / std) + ref_mean
        arr[mask, :3] = np.clip(corrected, 0, 255).astype(np.uint8)
        out.append(Image.fromarray(arr, mode="RGBA"))
    return out


def _color_hist(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    pixels = arr[mask][:, :3].astype(np.int32) // 64
    if len(pixels) == 0:
        return np.zeros(64, dtype=np.float64)
    indices = pixels[:, 0] * 16 + pixels[:, 1] * 4 + pixels[:, 2]
    hist = np.bincount(indices, minlength=64).astype(np.float64)
    total = hist.sum()
    return hist / total if total else hist


def appearance_similarity(a: Image.Image, b: Image.Image, size: int = 64) -> float:
    """Bbox-normalized shape + colour similarity (scale/position independent)."""
    arr_a = np.array(_rgba(a))
    arr_b = np.array(_rgba(b))
    mask_a = arr_a[:, :, 3] > 0
    mask_b = arr_b[:, :, 3] > 0
    if not mask_a.any() or not mask_b.any():
        return 0.0

    def normalized(mask: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(mask)
        crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        image = Image.fromarray((crop * 255).astype(np.uint8))
        return np.array(image.resize((size, size), Image.Resampling.NEAREST)) > 127

    shape_a = normalized(mask_a)
    shape_b = normalized(mask_b)
    union = np.logical_or(shape_a, shape_b).sum()
    shape_iou = float(np.logical_and(shape_a, shape_b).sum()) / float(union) if union else 0.0

    hist_a = _color_hist(arr_a, mask_a)
    hist_b = _color_hist(arr_b, mask_b)
    hist_similarity = float(np.minimum(hist_a, hist_b).sum())
    return round(0.55 * hist_similarity + 0.45 * shape_iou, 4)


def frame_stability(a: Image.Image, b: Image.Image) -> float:
    """0..1 similarity of silhouette, size, bbox and palette histogram."""
    arr_a = np.array(_rgba(a))
    arr_b = np.array(_rgba(b))
    mask_a = arr_a[:, :, 3] > 0
    mask_b = arr_b[:, :, 3] > 0
    if not mask_a.any() or not mask_b.any():
        return 0.0
    union = np.logical_or(mask_a, mask_b).sum()
    iou = float(np.logical_and(mask_a, mask_b).sum()) / float(union) if union else 0.0

    area_a, area_b = int(mask_a.sum()), int(mask_b.sum())
    area_ratio = min(area_a, area_b) / max(area_a, area_b)

    def bbox(mask: np.ndarray) -> tuple[int, int]:
        ys, xs = np.nonzero(mask)
        return int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)

    wa, ha = bbox(mask_a)
    wb, hb = bbox(mask_b)
    bbox_ratio = 0.5 * (min(wa, wb) / max(wa, wb) + min(ha, hb) / max(ha, hb))

    hist_a = _color_hist(arr_a, mask_a)
    hist_b = _color_hist(arr_b, mask_b)
    hist_similarity = float(np.minimum(hist_a, hist_b).sum())
    return round(0.4 * iou + 0.2 * area_ratio + 0.2 * bbox_ratio + 0.2 * hist_similarity, 4)


def best_stable_segment(
    frames: Sequence[Image.Image],
    threshold: float = 0.58,
    min_frames: int = 4,
) -> tuple[tuple[int, int] | None, list[float]]:
    """Longest contiguous run whose frames still resemble the first frame."""
    if not frames:
        return None, []
    scores = [1.0] + [frame_stability(frames[0], frame) for frame in frames[1:]]
    best: tuple[int, int] | None = None
    start: int | None = None
    for index, score in enumerate(scores):
        if score >= threshold:
            if start is None:
                start = index
        elif start is not None:
            end = index - 1
            if best is None or (end - start) > (best[1] - best[0]):
                best = (start, end)
            start = None
    if start is not None:
        end = len(scores) - 1
        if best is None or (end - start) > (best[1] - best[0]):
            best = (start, end)
    if best is None or best[1] - best[0] + 1 < min_frames:
        return None, scores
    return best, scores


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
    minimum = min_frames if min_frames is not None else max(4, n // 2)
    minimum = max(1, minimum)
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


def clean_color_islands(frames: Sequence[Image.Image], passes: int = 1) -> list[Image.Image]:
    """Replace isolated palette pixels with the local 3×3 majority colour."""
    out: list[Image.Image] = []
    for frame in frames:
        arr = np.array(_rgba(frame))
        for _ in range(max(1, passes)):
            source = arr.copy()
            mask = source[:, :, 3] > 0
            for y in range(1, source.shape[0] - 1):
                for x in range(1, source.shape[1] - 1):
                    if not mask[y, x]:
                        continue
                    block = source[y - 1 : y + 2, x - 1 : x + 2]
                    values = block[:, :, :3][block[:, :, 3] > 0]
                    if len(values) == 0:
                        continue
                    colors, counts = np.unique(values, axis=0, return_counts=True)
                    choice = int(np.argmax(counts))
                    if counts[choice] >= 5 and not np.array_equal(colors[choice], source[y, x, :3]):
                        arr[y, x, :3] = colors[choice]
        out.append(Image.fromarray(arr, mode="RGBA"))
    return out


def place_on_canvas(
    frames: Sequence[Image.Image],
    canvas_size: int,
    pivot: tuple[float, float] = (0.5, 0.78),
) -> list[Image.Image]:
    """Place character-sized frames on the shared action canvas at a fixed pivot."""
    if not frames:
        return []
    width, height = frames[0].size
    if width == canvas_size and height == canvas_size:
        return list(frames)
    x = int(round(pivot[0] * (canvas_size - width)))
    y = int(round(pivot[1] * (canvas_size - height)))
    out: list[Image.Image] = []
    for frame in frames:
        canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        canvas.paste(frame, (x, y), frame)
        out.append(canvas)
    return out


def rigid_motion_frames(
    frames: Sequence[Image.Image],
    base_img: Image.Image,
    key_color: tuple[int, int, int] | None = (255, 0, 255),
    character_size: int = 64,
    canvas_size: int = 96,
    pivot: tuple[float, float] = (0.5, 0.78),
    leg_x_gain: float = 4.0,
    leg_y_gain: float = 1.2,
    body_y_gain: float = 1.0,
    max_shift: int = 6,
) -> list[Image.Image]:
    """Drive the original base sprite with rigid leg/body motion measured from a clip.

    The model clip is only a motion reference: base pixels and colours are copied
    verbatim, so the result keeps the exact sprite palette and hard pixel grid.
    """
    if not frames:
        return []
    base = _rgba(base_img)
    if base.size != (character_size, character_size):
        base = base.resize((character_size, character_size), Image.Resampling.NEAREST)
    rig = analyze_sprite(base)
    hip = rig.hip_y
    cx = rig.cx
    base_arr = np.array(base)

    keyed = key_out_background(frames, key_color=key_color) if key_color else list(frames)
    locked = lock_background(keyed, reference_frames=1, margin_ratio=0.01)
    bbox = union_bbox(locked)
    if bbox is None:
        return [Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0)) for _ in frames]
    left, top, right, bottom = bbox
    side = max(right - left, bottom - top)
    ecx, ecy = (left + right) / 2.0, (top + bottom) / 2.0
    box = (
        int(round(ecx - side / 2)),
        int(round(ecy - side / 2)),
        int(round(ecx + side / 2)),
        int(round(ecy + side / 2)),
    )
    masks = [
        np.array(frame.crop(box).resize((character_size, character_size), Image.Resampling.NEAREST))[:, :, 3] > 0
        for frame in locked
    ]

    yy, xx = np.mgrid[0:character_size, 0:character_size]
    left_mask = (yy >= max(0, hip - 2)) & (xx < cx)
    right_mask = (yy >= max(0, hip - 2)) & (xx >= cx)
    upper_mask = yy < hip + 2

    def metrics(mask: np.ndarray) -> tuple[float, float, int, int, float]:
        left_pixels = mask & (xx < cx)
        right_pixels = mask & (xx >= cx)
        ly, lx = np.nonzero(left_pixels)
        ry, rx = np.nonzero(right_pixels)
        ys, _xs = np.nonzero(mask)
        return (
            float(lx.mean()) if len(lx) else cx,
            float(rx.mean()) if len(rx) else cx,
            int(ly.max()) if len(ly) else character_size - 1,
            int(ry.max()) if len(ry) else character_size - 1,
            float(ys[ys < hip].mean()) if (ys < hip).any() else 0.0,
        )

    if not masks:
        return []
    reference = metrics(masks[0])

    def clamp(value: float) -> int:
        return max(-max_shift, min(max_shift, int(round(value))))

    out: list[Image.Image] = []
    for mask in masks:
        current = metrics(mask)
        dxl = clamp((current[0] - reference[0]) * leg_x_gain)
        dxr = clamp((current[1] - reference[1]) * leg_x_gain)
        dyl = clamp((current[2] - reference[2]) * leg_y_gain)
        dyr = clamp((current[3] - reference[3]) * leg_y_gain)
        dyu = clamp((current[4] - reference[4]) * body_y_gain)
        canvas = Image.new("RGBA", (character_size, character_size), (0, 0, 0, 0))
        for mask_region, dx, dy in ((left_mask, dxl, dyl), (right_mask, dxr, dyr)):
            region = np.where(mask_region[:, :, None], base_arr, 0).astype(np.uint8)
            image = Image.fromarray(region, mode="RGBA")
            canvas.paste(image, (dx, dy), image)
        region = np.where(upper_mask[:, :, None], base_arr, 0).astype(np.uint8)
        image = Image.fromarray(region, mode="RGBA")
        canvas.paste(image, (0, dyu), image)
        out.append(place_on_canvas([canvas], canvas_size, pivot=pivot)[0])
    return out


def process_video(
    frames: Sequence[Image.Image],
    action: str,
    target_size: int = 64,
    palette_colors: Sequence[str] | np.ndarray | None = None,
    key_color: tuple[int, int, int] | None = (255, 0, 255),
    tolerance: float = 24.0,
    pivot: tuple[float, float] = (0.5, 0.88),
    loop: bool | None = None,
    color_reference: Image.Image | None = None,
    reference_image: Image.Image | None = None,
    min_base_similarity: float = 0.0,
    character_size: int | None = None,
    canvas_size: int | None = None,
    color_stabilize: bool = True,
    median_cleanup: bool = True,
    color_islands: bool = True,
    motion_mode: str = "render",
) -> VideoResult:
    """Full video-to-sprite pipeline for one action clip.

    ``color_reference`` supplies the base palette (identity anchor).
    ``reference_image`` is the procedural idle frame on the same canvas; the
    processed clip is rejected if it drifts too far from it.
    ``character_size``/``canvas_size`` let a 64px character sit on the 96px
    action canvas at the exact base scale.  Faithful providers pass
    ``color_stabilize=False`` and ``median_cleanup=False``.
    """
    source_count = len(frames)
    looping = action in LOOPING_ACTIONS if loop is None else loop
    character_size = int(character_size or target_size)
    final_size = int(canvas_size or character_size)

    if motion_mode == "rigid" and color_reference is not None:
        # Use the AI clip only for motion; keep the base sprite's exact pixels.
        cleaned = rigid_motion_frames(
            frames,
            color_reference,
            key_color=key_color,
            character_size=character_size,
            canvas_size=final_size,
            pivot=pivot,
        )
    else:
        keyed = key_out_background(frames, key_color=key_color, tolerance=tolerance) if key_color else list(frames)
        keyed = lock_background(
            keyed,
            reference_frames=1,
            margin_ratio=0.01 if looping else 0.08,
        )

        # Quantize at source resolution first: the AI video has tens of thousands
        # of anti-aliased colours, but the base sprite has ~30.  Snapping before
        # downsampling prevents colour confetti and preserves the base palette.
        palette = dominant_palette(color_reference, max_colors=32) if color_reference is not None else palette_colors
        if palette is not None:
            keyed = [snap_to_palette(frame, palette) for frame in keyed]
        if color_stabilize:
            keyed = stabilize_colors(keyed)
        if median_cleanup:
            keyed = [frame.filter(ImageFilter.MedianFilter(3)) for frame in keyed]

        small = pixelize_frames(keyed, target_size=character_size, palette_colors=palette)
        if median_cleanup:
            small = [frame.filter(ImageFilter.MedianFilter(3)) for frame in small]
        if palette is not None:
            small = [snap_to_palette(frame, palette) for frame in small]
        small = clean_alpha(small)
        registered, _offset = register_frames(small, pivot=pivot)
        cleaned = remove_flicker(registered)
        if color_islands:
            cleaned = clean_color_islands(cleaned)

        if final_size != character_size:
            cleaned = place_on_canvas(cleaned, final_size, pivot=pivot)

    base_similarity = 1.0
    if reference_image is not None:
        reference = _rgba(reference_image)
        if reference.size != (final_size, final_size):
            reference = reference.resize((final_size, final_size), Image.Resampling.NEAREST)
        base_similarity = float(np.mean([appearance_similarity(reference, frame) for frame in cleaned[:3]]))
        if base_similarity < min_base_similarity:
            raise VideoQualityError(
                f"{action}: clip re-renders the character too far from the base "
                f"(similarity {base_similarity:.2f} < {min_base_similarity:.2f})"
            )

    stability = 1.0
    stable_scores: list[float] = []
    trimmed = False
    if looping and len(cleaned) >= 3:
        segment, stable_scores = best_stable_segment(cleaned, threshold=0.58, min_frames=3)
        if segment is None:
            raise VideoQualityError(f"{action}: model clip drifted before a usable loop could be found")
        start, end = segment
        trimmed = start > 0 or end < len(cleaned) - 1
        cleaned = cleaned[start : end + 1]
        stability = float(np.mean(stable_scores[start : end + 1]))

    seam = 0.0
    if looping and len(cleaned) >= 2:
        start, end, seam = find_loop_segment(cleaned)
        cleaned = cleaned[start : end + 1]
        if len(cleaned) < 4:
            raise VideoQualityError(f"{action}: only {len(cleaned)} stable frames; need at least 4 for a loop")

    return VideoResult(
        frames=cleaned,
        action=action,
        target_size=final_size,
        pivot=pivot,
        loop=looping,
        seam_difference=round(seam, 6),
        key_poses=select_key_poses(cleaned, action),
        source_frames=source_count,
        key_color=key_color,
        stability=round(stability, 4),
        stable_frames=len(cleaned),
        trimmed=trimmed,
        stability_scores=tuple(stable_scores),
        base_similarity=round(base_similarity, 4),
        character_size=character_size,
        canvas_size=final_size,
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
