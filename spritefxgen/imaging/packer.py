"""Atlas packer: rectpack MaxRects to Aseprite json-hash format."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import rectpack
from PIL import Image


@dataclass
class FrameInput:
    id: str  # e.g. "player-run 0"
    image: Image.Image
    duration_ms: int = 100
    tag: str = ""
    pivot: tuple[float, float] = (0.5, 1.0)
    loop: bool | None = None  # tag-level playback flag; None when unknown
    events: tuple[str, ...] = ()  # gameplay events fired on this frame


def extrude_image(img: Image.Image) -> Image.Image:
    """Duplicate 1px border pixels outward to prevent texture filtering seams."""
    w, h = img.size
    rgba = img.convert("RGBA")
    src = np.array(rgba)

    dst = np.zeros((h + 2, w + 2, 4), dtype=np.uint8)
    # Inner image
    dst[1 : h + 1, 1 : w + 1] = src

    # Edges
    dst[0, 1 : w + 1] = src[0, :]
    dst[h + 1, 1 : w + 1] = src[h - 1, :]
    dst[1 : h + 1, 0] = src[:, 0]
    dst[1 : h + 1, w + 1] = src[:, w - 1]

    # Corners
    dst[0, 0] = src[0, 0]
    dst[0, w + 1] = src[0, w - 1]
    dst[h + 1, 0] = src[h - 1, 0]
    dst[h + 1, w + 1] = src[h - 1, w - 1]

    return Image.fromarray(dst, mode="RGBA")


def next_power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 0 else 1


def pack_atlas(
    frames: list[FrameInput],
    padding: int = 2,
    extrude: bool = False,
    image_filename: str = "atlas.png",
) -> tuple[Image.Image, dict[str, Any]]:
    """Pack multiple frames into a single atlas PNG and Aseprite JSON-hash dictionary."""
    if not frames:
        raise ValueError("no frames to pack into atlas")

    # Prepare images with optional extrusion
    processed_images: dict[str, Image.Image] = {}
    rect_sizes: dict[str, tuple[int, int]] = {}

    for f in frames:
        img = extrude_image(f.image) if extrude else f.image.convert("RGBA")
        processed_images[f.id] = img
        # Include padding in packed dimensions
        w, h = img.size
        rect_sizes[f.id] = (w + padding, h + padding)

    # Estimate starting bin size
    total_area = sum(w * h for w, h in rect_sizes.values())
    max_w = max(w for w, _ in rect_sizes.values())
    max_h = max(h for _, h in rect_sizes.values())
    side = max(64, next_power_of_two(int(math.sqrt(total_area * 1.4))), next_power_of_two(max(max_w, max_h)))

    # Try packing into increasing square power-of-two bins until all fit
    packer = None
    max_side = 4096
    while side <= max_side:
        p = rectpack.newPacker(
            pack_algo=rectpack.MaxRectsBlsf,
            rotation=False,
        )
        p.add_bin(side, side)
        for f in frames:
            w, h = rect_sizes[f.id]
            p.add_rect(w, h, rid=f.id)
        p.pack()

        packed_rects = p.rect_list()
        if len(packed_rects) == len(frames):
            packer = p
            break
        side *= 2

    if packer is None:
        raise RuntimeError("could not pack sprites into max 4096x4096 atlas bin")

    # Determine bounding dimensions of packed content
    all_packed = packer.rect_list()
    rect_map = {r[5]: r for r in all_packed}
    max_x = max(r[1] + r[3] for r in all_packed)
    max_y = max(r[2] + r[4] for r in all_packed)

    atlas_w = max(64, next_power_of_two(max_x))
    atlas_h = max(64, next_power_of_two(max_y))

    atlas_img = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))

    aseprite_frames: dict[str, Any] = {}
    tag_ranges: dict[str, list[int]] = {}
    tag_loop: dict[str, bool] = {}
    tag_events: dict[str, list[tuple[int, str]]] = {}

    for frame_index, frame_input in enumerate(frames):
        rect = rect_map[frame_input.id]
        _bin, rx, ry, _rw, _rh, rid = rect
        orig_w, orig_h = frame_input.image.size

        proc_img = processed_images[rid]
        atlas_img.paste(proc_img, (rx, ry), proc_img)

        # Calculate coordinates for Aseprite JSON
        # If extruded, inner frame is shifted by 1px
        inner_x = rx + 1 if extrude else rx
        inner_y = ry + 1 if extrude else ry

        aseprite_frames[rid] = {
            "frame": {
                "x": int(inner_x),
                "y": int(inner_y),
                "w": int(orig_w),
                "h": int(orig_h),
            },
            "rotated": False,
            "trimmed": False,
            "spriteSourceSize": {
                "x": 0,
                "y": 0,
                "w": int(orig_w),
                "h": int(orig_h),
            },
            "sourceSize": {
                "w": int(orig_w),
                "h": int(orig_h),
            },
            "duration": frame_input.duration_ms,
            "pivot": {
                "x": frame_input.pivot[0],
                "y": frame_input.pivot[1],
            },
        }

        tag = frame_input.tag or frame_input.id.rsplit(" ", 1)[0]
        tag_ranges.setdefault(tag, []).append(frame_index)
        if frame_input.loop is not None:
            tag_loop[tag] = frame_input.loop
        for event_name in frame_input.events:
            tag_events.setdefault(tag, []).append((frame_index, event_name))

    frame_tags = []
    for tag_name, indices in tag_ranges.items():
        tag_start = min(indices)
        tag: dict[str, Any] = {
            "name": tag_name,
            "from": tag_start,
            "to": max(indices),
            "direction": "forward",
        }
        if tag_name in tag_loop:
            tag["loop"] = tag_loop[tag_name]
        events = [
            {"frame": frame_index - tag_start, "name": event_name}
            for frame_index, event_name in tag_events.get(tag_name, [])
        ]
        if events:
            tag["events"] = events
        frame_tags.append(tag)

    json_data = {
        "frames": aseprite_frames,
        "meta": {
            "app": "SpriteFXGen",
            "version": "0.1.0",
            "image": image_filename,
            "format": "RGBA8888",
            "size": {"w": atlas_w, "h": atlas_h},
            "scale": "1",
            "frameTags": frame_tags,
        },
    }

    return atlas_img, json_data
