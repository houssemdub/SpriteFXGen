"""Palette utilities: parsing, color distance, and palette snapping."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from PIL import Image


def parse_hex_color(c: str) -> tuple[int, int, int]:
    h = c.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    if len(h) == 8:
        h = h[2:] if c.strip().upper().startswith("FF") else h[:6]
    if len(h) != 6:
        raise ValueError(f"invalid hex color: {c!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def parse_palette(colors: Sequence[str]) -> np.ndarray:
    """Parse list of hex colors to uint8 array [k, 3]."""
    if not colors:
        return np.zeros((0, 3), dtype=np.uint8)
    parsed = [parse_hex_color(c) for c in colors]
    return np.asarray(parsed, dtype=np.uint8)


def palette_hash(colors: Sequence[str]) -> str:
    norm = ",".join(c.strip().lower() for c in colors)
    return hashlib.sha256(norm.encode()).hexdigest()[:16]


def make_ramp(colors: Sequence[str], n: int = 8) -> list[str]:
    """Extract a dark-to-bright color ramp from the given palette using luminance."""
    if not colors:
        return ["#000000", "#ffffff"]
    if len(colors) <= n:
        return list(colors)

    parsed = [(c, parse_hex_color(c)) for c in colors]
    # Calculate luminance
    with_lum = [(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2], c) for c, rgb in parsed]
    sorted_cols = [c for _, c in sorted(with_lum, key=lambda x: x[0])]

    # Evenly pick n colors from darkest to brightest
    indices = np.linspace(0, len(sorted_cols) - 1, n, dtype=int)
    return [sorted_cols[idx] for idx in indices]


def snap_to_palette(image: Image.Image, palette_colors: Sequence[str] | np.ndarray) -> Image.Image:
    """Snap non-transparent pixels to closest color in palette using Euclidean distance."""
    pal = palette_colors if isinstance(palette_colors, np.ndarray) else parse_palette(palette_colors)
    if len(pal) == 0:
        return image

    rgba = image.convert("RGBA")
    arr = np.array(rgba)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]

    # Find non-transparent pixels
    mask = alpha > 0
    if not np.any(mask):
        return rgba

    pixels = rgb[mask]  # [N, 3]

    # Compute Euclidean distance squared between pixels and palette: [N, 1, 3] - [1, K, 3]
    diff = pixels[:, np.newaxis, :] - pal[np.newaxis, :, :]  # [N, K, 3]
    dist_sq = np.sum(diff.astype(np.int32) ** 2, axis=2)  # [N, K]
    nearest_idx = np.argmin(dist_sq, axis=1)  # [N]

    rgb[mask] = pal[nearest_idx]
    arr[:, :, :3] = rgb
    return Image.fromarray(arr, mode="RGBA")
