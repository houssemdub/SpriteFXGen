"""Deterministic test provider producing predictable placeholder pixel art."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from ..imaging.palette import parse_palette
from .base import AssetSpec, GeneratedImage


class FakeProvider:
    """Generates deterministic 64x64 RGBA images for CPU-only testing."""

    def __init__(self):
        self._meta: dict[str, Any] = {}

    def generate(self, spec: AssetSpec, seed: int, n: int) -> list[GeneratedImage]:
        colors = parse_palette(spec.palette)
        if len(colors) == 0:
            colors = np.array([[200, 50, 50], [50, 200, 50], [50, 50, 200], [240, 240, 240]], dtype=np.uint8)

        images: list[GeneratedImage] = []
        for i in range(n):
            item_seed = (seed + i) & 0xFFFFFFFF
            rng = np.random.default_rng(item_seed)

            # 64x64 canvas
            canvas = np.zeros((64, 64, 4), dtype=np.uint8)

            # Determine shape parameters deterministically from prompt and seed
            color_idx1 = rng.integers(0, len(colors))
            color_idx2 = rng.integers(0, len(colors))
            c1 = colors[color_idx1]
            c2 = colors[color_idx2]

            # Draw a bottle/vessel shape or creature silhouette
            # Centered around (32, 40), bottom anchored
            w_body = rng.integers(16, 26)
            h_body = rng.integers(20, 32)
            left = 32 - w_body // 2
            right = left + w_body
            bottom = 58
            top = bottom - h_body

            # Main body
            canvas[top:bottom, left:right, :3] = c1
            canvas[top:bottom, left:right, 3] = 255

            # Neck
            neck_w = rng.integers(6, 10)
            neck_h = rng.integers(6, 12)
            n_left = 32 - neck_w // 2
            n_top = top - neck_h
            canvas[n_top:top, n_left : n_left + neck_w, :3] = c2
            canvas[n_top:top, n_left : n_left + neck_w, 3] = 255

            # Stopper/cork
            cork_top = max(2, n_top - 4)
            cork_left = 32 - (neck_w // 2 + 1)
            canvas[cork_top:n_top, cork_left : cork_left + neck_w + 2, :3] = colors[0]
            canvas[cork_top:n_top, cork_left : cork_left + neck_w + 2, 3] = 255

            # Highlight pixel streaks
            canvas[top + 4 : bottom - 4, left + 2, :3] = colors[-1]
            canvas[top + 4 : bottom - 4, left + 2, 3] = 255

            img = Image.fromarray(canvas, mode="RGBA")
            images.append(
                GeneratedImage(
                    image=img,
                    seed=item_seed,
                    index=i,
                    meta={"item_seed": item_seed, "variant": i},
                )
            )

        self._meta = {
            "provider": "fake",
            "seed": seed,
            "n": n,
            "prompt": spec.prompt,
            "caption": spec.caption or spec.prompt,
            "palette_id": spec.palette_id,
        }
        return images

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)
