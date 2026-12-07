"""Deterministic sprite quality scoring for automatic variant selection.

The scores are deliberately simple and explainable: they measure how much of the
canvas is used, how clean the silhouette is, whether the sprite is one connected
object, and how much stray pixel noise it carries.  No models, no randomness.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image


def _components(mask: np.ndarray) -> list[int]:
    """Connected-component sizes (4-connected) for a boolean mask."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    sizes: list[int] = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            size = 0
            while stack:
                cy, cx = stack.pop()
                size += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            sizes.append(size)
    return sizes


def _stray_ratio(mask: np.ndarray) -> float:
    """Fraction of opaque pixels with at most one opaque 8-neighbour."""
    h, w = mask.shape
    neighbours = np.zeros((h, w), dtype=np.int16)
    padded = np.pad(mask, 1).astype(np.int16)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            neighbours += padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
    opaque = int(mask.sum())
    if opaque == 0:
        return 0.0
    return float((mask & (neighbours <= 1)).sum()) / opaque


def _symmetry(mask: np.ndarray) -> float:
    """Horizontal symmetry of the silhouette inside its bounding box."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = mask[y0:y1, x0:x1]
    flipped = np.fliplr(crop)
    union = np.logical_or(crop, flipped).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(crop, flipped).sum()) / float(union)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _band_score(value: float, low: float, high: float, feather: float) -> float:
    """1 inside [low, high], falling smoothly to 0 at the feathered edges."""
    if low <= value <= high:
        return 1.0
    if value < low:
        return _clamp01(1.0 - (low - value) / max(1e-6, feather))
    return _clamp01(1.0 - (value - high) / max(1e-6, feather))


def score_sprite(image: Image.Image) -> dict[str, float]:
    """Score a normalized sprite from 0 to 100 with per-component diagnostics."""
    rgba = image.convert("RGBA")
    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    mask = alpha > 0
    opaque = int(mask.sum())
    canvas = max(1, rgba.width * rgba.height)

    if opaque == 0:
        return {
            "score": 0.0,
            "coverage": 0.0,
            "bbox_fill": 0.0,
            "largest_component": 0.0,
            "stray": 1.0,
            "symmetry": 0.0,
            "colors": 0.0,
            "margin": 0.0,
        }

    ys, xs = np.nonzero(mask)
    bw = max(1, int(xs.max() - xs.min()) + 1)
    bh = max(1, int(ys.max() - ys.min()) + 1)
    bbox_area = bw * bh

    coverage = opaque / canvas
    bbox_fill = opaque / bbox_area
    components = _components(mask)
    largest = (max(components) / opaque) if components else 0.0
    stray = _stray_ratio(mask)
    symmetry = _symmetry(mask)
    colors = len(np.unique(arr[mask, :3], axis=0))

    # Touching the canvas edge suggests the subject was cropped.
    touches = int(xs.min() == 0) + int(ys.min() == 0) + int(xs.max() == rgba.width - 1)
    touches += int(ys.max() == rgba.height - 1)
    margin = 1.0 - touches / 4.0

    score = (
        30.0 * _band_score(coverage, 0.10, 0.48, 0.12)
        + 22.0 * _band_score(bbox_fill, 0.32, 0.82, 0.20)
        + 20.0 * largest
        + 12.0 * (1.0 - min(1.0, stray / 0.12))
        + 8.0 * symmetry
        + 4.0 * (1.0 if 2 <= colors <= 24 else 0.4)
        + 4.0 * margin
    )
    return {
        "score": round(score, 2),
        "coverage": round(coverage, 4),
        "bbox_fill": round(bbox_fill, 4),
        "largest_component": round(largest, 4),
        "stray": round(stray, 4),
        "symmetry": round(symmetry, 4),
        "colors": float(colors),
        "margin": round(margin, 4),
    }


def score_variants(images: Sequence[Image.Image]) -> list[dict[str, float]]:
    return [score_sprite(image) for image in images]


def pick_best_variant(images: Sequence[Image.Image]) -> int:
    """Return the index of the highest-scoring variant (earliest wins ties)."""
    if not images:
        raise ValueError("no images to score")
    scores = [score_sprite(image)["score"] for image in images]
    return int(np.argmax(scores))
