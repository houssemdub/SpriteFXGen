"""RD Flow 64 generation provider with GPU locking and strict memory discipline."""

from __future__ import annotations

import gc
import sys
import threading
from pathlib import Path
from typing import Any

from .base import AssetSpec, GeneratedImage

# Global single-GPU lock across the process
_GPU_LOCK = threading.Lock()


class RDFlowProvider:
    """Wrapper around RD Flow 64 text-to-image inference pipeline."""

    def __init__(self, vendor_path: Path | None = None):
        repo_root = Path(__file__).resolve().parent.parent.parent
        self.vendor_path = vendor_path or (repo_root / "vendor" / "rd-flow-64")
        if str(self.vendor_path) not in sys.path and self.vendor_path.is_dir():
            sys.path.insert(0, str(self.vendor_path))
        self._meta: dict[str, Any] = {}

    def generate(self, spec: AssetSpec, seed: int, n: int) -> list[GeneratedImage]:
        import torch  # noqa: PLC0415
        from rdflow import Pipeline  # noqa: PLC0415

        with _GPU_LOCK:
            pipe = None
            try:
                pipe = Pipeline.load()
                raw_images = pipe(
                    caption=spec.caption or spec.prompt,
                    n=n,
                    seed=seed,
                    transparent=True,
                    palette=spec.palette if spec.palette else None,
                )
                images: list[GeneratedImage] = []
                for idx, img in enumerate(raw_images):
                    item_seed = seed + idx
                    images.append(
                        GeneratedImage(
                            image=img,
                            seed=item_seed,
                            index=idx,
                            meta={"item_seed": item_seed, "variant": idx},
                        )
                    )

                self._meta = {
                    "provider": "rdflow",
                    "seed": seed,
                    "n": n,
                    "prompt": spec.prompt,
                    "caption": spec.caption,
                    "palette_id": spec.palette_id,
                    "transparent": True,
                }
                return images
            finally:
                if pipe is not None:
                    del pipe
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)
