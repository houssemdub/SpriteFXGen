"""Local Wan 2.2 video provider plus a deterministic fake for CPU tests.

Wan 2.2 TI2V-5B is Apache-2.0 and runs offline after the weights are downloaded.
The provider loads diffusers lazily, uses sequential CPU offload to stay inside a
10 GB VRAM budget, and unloads before RD Flow can load again.
"""

from __future__ import annotations

import gc
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .. import config

logger = logging.getLogger("spritefxgen.providers.wan")

KEY_COLOR = (255, 0, 255)
_GPU_LOCK = threading.Lock()


class WanUnavailableError(RuntimeError):
    """Raised when Wan weights, torch CUDA, or diffusers are not available."""


ACTION_PROMPTS: dict[str, str] = {
    "idle": "breathes gently in place, shoulders rising and falling, no stepping",
    "afk": "stands relaxed and sways slowly in place",
    "walk": "walks in place with a steady alternating gait",
    "run": "runs in place with a fast springy gait",
    "crouch": "holds a low crouched stance and breathes",
    "jump": "crouches, jumps straight up and lands again",
    "attack": "performs one quick attack toward the right, then recovers",
    "hurt": "recoils from a hit, shakes, then settles",
    "death": "staggers and collapses to the ground, then stays still",
}

NEGATIVE_PROMPT = (
    "morphing, melting, dissolving, rotation, turning around, changing shape, changing colours, "
    "colour bleeding, background objects, shadows, floor, extra limbs, extra legs, extra arms, "
    "duplicated limbs, blur, noise, flicker, purple fringes, pink fringes, text, watermark, letters"
)


def _settings(ws: config.Workspace) -> dict[str, Any]:
    cfg = ws.load()
    return (cfg.get("animation") or {}).get("video") or {}


class WanVideoProvider:
    """Image-to-video clips from a local Wan 2.2 TI2V-5B diffusers checkpoint."""

    name = "wan"

    def __init__(self, ws: config.Workspace, settings: dict[str, Any] | None = None):
        self.ws = ws
        self.settings = settings or _settings(ws)
        model_path = Path(self.settings.get("model", "vendor/wan2.2-ti2v-5b"))
        self.model_dir = model_path if model_path.is_absolute() else ws.repo_root / model_path
        self._pipe: Any = None
        self._torch: Any = None

    def available(self) -> bool:
        if not self.model_dir.is_dir():
            return False
        try:
            import torch

            return bool(torch.cuda.is_available())
        except ImportError:
            return False

    def load(self) -> Any:
        if self._pipe is not None:
            return self._pipe
        if not self.available():
            raise WanUnavailableError(f"Wan model or CUDA unavailable at {self.model_dir}")
        import torch
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

        self._torch = torch
        logger.info("loading Wan 2.2 from %s (sequential CPU offload)", self.model_dir)
        vae = AutoencoderKLWan.from_pretrained(str(self.model_dir), subfolder="vae", torch_dtype=torch.float32)
        pipe = WanImageToVideoPipeline.from_pretrained(
            str(self.model_dir), vae=vae, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        offload = str(self.settings.get("offload", "sequential"))
        if offload == "model":
            pipe.enable_model_cpu_offload()
        else:
            pipe.enable_sequential_cpu_offload()
        for method in ("enable_vae_slicing", "enable_vae_tiling"):
            if hasattr(pipe, method):
                getattr(pipe, method)()
        lora = str(self.settings.get("lora") or "")
        if lora:
            lora_path = Path(lora)
            if not lora_path.is_absolute():
                lora_path = self.ws.repo_root / lora_path
            logger.info("loading video LoRA from %s", lora_path)
            pipe.load_lora_weights(str(lora_path))
        self._pipe = pipe
        return pipe

    def _input_image(self, base_img: Image.Image, width: int, height: int) -> Image.Image:
        sprite = base_img.convert("RGBA")
        fraction = float(self.settings.get("character_fraction", 0.55))
        scale = max(1, int(min(width, height) * fraction / max(sprite.width, sprite.height)))
        big = sprite.resize((sprite.width * scale, sprite.height * scale), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (width, height), KEY_COLOR)
        x = (width - big.width) // 2
        y = height - big.height - height // 8
        canvas.paste(big, (x, y), big)
        return canvas

    def generate_clip(
        self,
        base_img: Image.Image,
        action: str,
        seed: int = 7,
        num_frames: int | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
    ) -> list[Image.Image]:
        pipe = self.load()
        torch = self._torch
        width = int(width or self.settings.get("width", 480))
        height = int(height or self.settings.get("height", 480))
        num_frames = int(num_frames or self.settings.get("frames", 49))
        # Wan expects 4n+1 frames.
        num_frames = max(5, ((num_frames - 1) // 4) * 4 + 1)
        steps = int(steps or self.settings.get("steps", 30))
        guidance = float(self.settings.get("guidance", 1.0))

        image = self._input_image(base_img, width, height)
        prompt = (
            f"A single game character on a plain flat pure magenta background, {ACTION_PROMPTS.get(action, action)}. "
            "Keep the character facing exactly the same direction as the reference image; do not rotate or turn. "
            "Keep exactly the same design, silhouette, proportions, colours, sunglasses, sword and facial features "
            "in every frame. Only the legs and arms move in a small natural cycle. "
            "Locked camera, no zoom, no pan, no shadows, no floor, no background details, crisp solid colours, "
            "the whole body visible with a clear margin on every side."
        )
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        with _GPU_LOCK:
            result = pipe(
                image=image,
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
                output_type="pil",
            ).frames[0]
        return [frame.convert("RGBA") for frame in result]

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": "wan",
            "model": str(self.model_dir),
            "model_id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "license": "Apache-2.0",
            "width": int(self.settings.get("width", 480)),
            "height": int(self.settings.get("height", 480)),
            "frames": int(self.settings.get("frames", 49)),
            "steps": int(self.settings.get("steps", 30)),
            "guidance": float(self.settings.get("guidance", 1.0)),
            "offload": str(self.settings.get("offload", "sequential")),
            "fps": 24,
            "lora": str(self.settings.get("lora") or ""),
        }

    def unload(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class FakeVideoProvider:
    """Deterministic moving-sprite clip for CPU tests and demos."""

    name = "fake"

    def __init__(self, ws: config.Workspace, settings: dict[str, Any] | None = None):
        self.ws = ws
        self.settings = settings or {}

    def available(self) -> bool:
        return True

    def generate_clip(
        self,
        base_img: Image.Image,
        action: str,
        seed: int = 7,
        num_frames: int | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
    ) -> list[Image.Image]:
        frames = int(num_frames or 16)
        size = 256
        sprite = base_img.convert("RGBA")
        scale = max(1, int(size * 0.5 / max(sprite.width, sprite.height)))
        big = sprite.resize((sprite.width * scale, sprite.height * scale), Image.Resampling.NEAREST)
        out: list[Image.Image] = []
        for index in range(frames):
            phase = 2.0 * np.pi * index / max(1, frames)
            if action in ("jump", "run"):
                y_off = int(round(-10 * abs(np.sin(phase))))
            else:
                y_off = int(round(2 * np.sin(phase)))
            x_off = int(round(4 * np.sin(phase))) if action not in ("idle", "afk") else 0
            canvas = Image.new("RGBA", (size, size), (*KEY_COLOR, 255))
            x = (size - big.width) // 2 + x_off
            y = size - big.height - size // 8 + y_off
            canvas.paste(big, (x, y), big)
            out.append(canvas)
        return out

    def metadata(self) -> dict[str, Any]:
        return {"provider": "fake", "model_id": "fake-video", "license": "test-only"}

    def unload(self) -> None:
        return None


def get_video_provider(name: str | None, ws: config.Workspace) -> WanVideoProvider | FakeVideoProvider:
    provider = (name or _settings(ws).get("provider") or "auto").lower()
    if provider == "fake":
        return FakeVideoProvider(ws)
    if provider in ("comfyui", "wan14b"):
        from .comfyui import ComfyUIVideoProvider

        return ComfyUIVideoProvider(ws)
    if provider == "auto":
        from .comfyui import ComfyUIVideoProvider

        comfy = ComfyUIVideoProvider(ws)
        if comfy.available():
            return comfy
        return WanVideoProvider(ws)
    if provider == "wan":
        return WanVideoProvider(ws)
    raise ValueError(f"unknown video provider: {name!r}")
