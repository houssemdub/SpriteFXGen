"""Event-driven effect layers for video frames.

Pixelfx sheets are composited at the metadata event frames (hit, land, ...), so
hand-plotted slash/dust garnish is not needed for the video backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PIL import Image


def extract_sheet_frames(sheet_png: Any, sheet_json: Any) -> list[Image.Image]:
    """Crop an Aseprite-style pixelfx sheet into frames."""
    import json
    from pathlib import Path

    data = json.loads(Path(sheet_json).read_text(encoding="utf-8"))
    sheet = Image.open(sheet_png).convert("RGBA")
    frames: list[Image.Image] = []
    for entry in data.get("frames", []):
        rect = entry["frame"]
        frames.append(
            sheet.crop(
                (
                    int(rect["x"]),
                    int(rect["y"]),
                    int(rect["x"]) + int(rect["w"]),
                    int(rect["y"]) + int(rect["h"]),
                )
            )
        )
    return frames


def composite_events(
    frames: Sequence[Image.Image],
    events: Sequence[dict[str, Any]],
    effects: dict[str, list[Image.Image]],
    anchor: tuple[float, float] = (0.5, 0.55),
) -> list[Image.Image]:
    """Paste each event's effect frames starting at the event frame."""
    out = [frame.copy() for frame in frames]
    if not out:
        return out
    width, height = out[0].size
    for event in events:
        effect = effects.get(str(event.get("name", "")))
        if not effect:
            continue
        start = int(event.get("frame", 0))
        for offset, layer in enumerate(effect):
            index = start + offset
            if index >= len(out):
                break
            x = int(round(anchor[0] * width - layer.width / 2.0))
            y = int(round(anchor[1] * height - layer.height / 2.0))
            out[index].paste(layer, (x, y), layer)
    return out
