"""Image normalization: k-centroid downscaling, canvas framing, anchoring, outlines."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

from .palette import parse_palette, snap_to_palette


def k_centroid_downscale(
    image: Image.Image,
    target_w: int,
    target_h: int,
    palette_colors: Sequence[str] | np.ndarray | None = None,
) -> Image.Image:
    """Downscale pixel art using centroid/dominant color selection per grid cell.

    Avoids interpolation blur and preserves sharp pixel art colors and transparency.
    """
    src = image.convert("RGBA")
    src_w, src_h = src.size
    if src_w == target_w and src_h == target_h:
        if palette_colors is not None and len(palette_colors) > 0:
            return snap_to_palette(src, palette_colors)
        return src

    src_arr = np.array(src)
    dst_arr = np.zeros((target_h, target_w, 4), dtype=np.uint8)

    pal = None
    if palette_colors is not None and len(palette_colors) > 0:
        pal = palette_colors if isinstance(palette_colors, np.ndarray) else parse_palette(palette_colors)

    for dst_y in range(target_h):
        y0 = int(dst_y * src_h / target_h)
        y1 = max(y0 + 1, int((dst_y + 1) * src_h / target_h))
        for dst_x in range(target_w):
            x0 = int(dst_x * src_w / target_w)
            x1 = max(x0 + 1, int((dst_x + 1) * src_w / target_w))

            block = src_arr[y0:y1, x0:x1]
            block_alpha = block[:, :, 3]
            opaque_mask = block_alpha > 127

            # If less than half the block is opaque, mark as transparent
            if np.count_nonzero(opaque_mask) < (block.shape[0] * block.shape[1] / 2.0):
                dst_arr[dst_y, dst_x] = [0, 0, 0, 0]
                continue

            opaque_rgb = block[:, :, :3][opaque_mask]  # [M, 3]

            # Find dominant color by unique count
            unq, counts = np.unique(opaque_rgb, axis=0, return_counts=True)
            chosen_rgb = unq[np.argmax(counts)]

            dst_arr[dst_y, dst_x] = [chosen_rgb[0], chosen_rgb[1], chosen_rgb[2], 255]

    result = Image.fromarray(dst_arr, mode="RGBA")
    if pal is not None and len(pal) > 0:
        result = snap_to_palette(result, pal)
    return result


def get_bounding_box(image: Image.Image) -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) of non-transparent pixels, or None if empty."""
    arr = np.array(image.convert("RGBA"))
    alpha = arr[:, :, 3]
    nonzero = np.argwhere(alpha > 0)
    if nonzero.size == 0:
        return None
    top, left = nonzero.min(axis=0)
    bottom, right = nonzero.max(axis=0) + 1
    return int(left), int(top), int(right), int(bottom)


def enforce_anchor(
    image: Image.Image,
    target_w: int,
    target_h: int,
    anchor: str = "feet",
) -> Image.Image:
    """Trim transparent borders and position the sprite on target canvas according to anchor."""
    src = image.convert("RGBA")
    bbox = get_bounding_box(src)
    if bbox is None:
        return Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))

    cropped = src.crop(bbox)
    c_w, c_h = cropped.size

    # If cropped sprite is larger than target canvas, fit it
    if c_w > target_w or c_h > target_h:
        scale = min(target_w / c_w, target_h / c_h)
        new_w = max(1, int(c_w * scale))
        new_h = max(1, int(c_h * scale))
        cropped = cropped.resize((new_w, new_h), resample=Image.Resampling.NEAREST)
        c_w, c_h = cropped.size

    out = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))

    # Horizontal center
    x = (target_w - c_w) // 2

    # Vertical anchor
    if anchor == "feet":
        y = target_h - c_h
    elif anchor == "top":
        y = 0
    else:  # center
        y = (target_h - c_h) // 2

    out.paste(cropped, (x, y), cropped)
    return out


def apply_outline(image: Image.Image, outline_color: tuple[int, int, int] = (20, 20, 20)) -> Image.Image:
    """Add a 1px border around opaque pixels on transparent areas."""
    src = image.convert("RGBA")
    arr = np.array(src)
    alpha = arr[:, :, 3]
    h, w = alpha.shape

    opaque = alpha > 0
    outline_mask = np.zeros((h, w), dtype=bool)

    # 4-way neighbor shifts
    shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for dy, dx in shifts:
        rolled = np.roll(np.roll(opaque, dy, axis=0), dx, axis=1)
        # zero out boundaries caused by rolling
        if dy == 1:
            rolled[0, :] = False
        elif dy == -1:
            rolled[-1, :] = False
        if dx == 1:
            rolled[:, 0] = False
        elif dx == -1:
            rolled[:, -1] = False
        outline_mask |= rolled

    # Outline applies only to currently transparent pixels
    outline_mask &= ~opaque

    out_arr = arr.copy()
    out_arr[outline_mask] = [*outline_color, 255]
    return Image.fromarray(out_arr, mode="RGBA")


def normalize_sprite(
    image: Image.Image,
    target_w: int,
    target_h: int,
    palette_colors: Sequence[str] | np.ndarray | None = None,
    anchor: str = "feet",
    outline: bool = False,
) -> Image.Image:
    """Full normalization pipeline: downscale -> palette snap -> anchor/frame -> outline."""
    # 1. Downscale to target dimensions if source is larger (e.g. 64x64 -> 32x32)
    img = k_centroid_downscale(image, target_w, target_h, palette_colors)

    # 2. Anchor framing (e.g. feet touching floor).  A feet-anchored sprite that
    #    touches the bottom row has no room for its bottom outline pixel, so
    #    reserve one row before outlining and frame into that reduced height.
    bottom_margin = 1 if outline and anchor == "feet" else 0
    frame_h = max(1, target_h - bottom_margin)
    img = enforce_anchor(img, target_w, frame_h, anchor=anchor)
    if bottom_margin:
        canvas = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
        canvas.paste(img, (0, 0), img)
        img = canvas

    # 3. Palette snap
    if palette_colors is not None and len(palette_colors) > 0:
        img = snap_to_palette(img, palette_colors)

    # 4. Optional outline
    if outline:
        pal = palette_colors if isinstance(palette_colors, np.ndarray) else parse_palette(palette_colors or [])
        darkest = tuple(int(x) for x in pal[0]) if len(pal) > 0 else (20, 20, 20)
        img = apply_outline(img, outline_color=darkest)
        if palette_colors is not None and len(palette_colors) > 0:
            img = snap_to_palette(img, palette_colors)

    return img
