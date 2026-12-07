"""ComfyUI video provider for Wan 2.2 I2V-A14B + pixel-animate LoRA.

Runs the portable ComfyUI build on 127.0.0.1, submits a minimal API workflow
(GGUF expert pair, lightx2v 4-step LoRAs, Wan2-2-pixel-animate adapter), and
returns the decoded frames.  The server is started lazily and models are freed
after the batch so RD Flow can use the GPU.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from .. import config
from .wan import ACTION_PROMPTS, KEY_COLOR

logger = logging.getLogger("spritefxgen.providers.comfyui")

NEGATIVE_PROMPT = (
    "blurry, smooth 3d render, realistic, photographic, morphing, melting, dissolving, "
    "rotation, turning around, changing shape, changing colours, colour bleeding, "
    "background details, scenery, shadows, floor, extra limbs, duplicated limbs, text, "
    "watermark, letters, flicker, noise, purple fringes, pink fringes"
)

_GPU_LOCK = threading.Lock()


def _settings(ws: config.Workspace) -> dict[str, Any]:
    cfg = ws.load()
    return (cfg.get("animation") or {}).get("video", {}).get("comfyui") or {}


class ComfyUIUnavailableError(RuntimeError):
    """Raised when the portable ComfyUI install or its models are missing."""


def build_workflow(
    settings: dict[str, Any],
    image_name: str,
    prompt: str,
    seed: int,
    width: int,
    height: int,
    length: int,
    motion: float,
    filename_prefix: str = "sfxg_wan14b",
) -> dict[str, Any]:
    """Minimal API workflow: WanImageToVideo/PainterI2V -> high/low 4-step samplers."""
    high_unet = settings.get("high_unet", "wan2.2_i2v_high_noise_14B_Q3_K_M.gguf")
    low_unet = settings.get("low_unet", "wan2.2_i2v_low_noise_14B_Q3_K_M.gguf")
    high_lora = settings.get("high_lora", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors")
    low_lora = settings.get("low_lora", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors")
    adapter = settings.get("adapter", "wan2.2_animate_adapter_model.safetensors")
    clip_name = settings.get("clip", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    vae_name = settings.get("vae", "wan_2.1_vae.safetensors")
    steps = int(settings.get("steps", 4))
    cfg = float(settings.get("cfg", 1.1))
    shift = float(settings.get("shift", 5.0))
    sampler = str(settings.get("sampler", "ddim"))
    scheduler = str(settings.get("scheduler", "simple"))
    boundary = max(1, steps // 2)

    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": high_unet}},
        "2": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": high_lora, "strength_model": 1.0},
        },
        "3": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["2", 0], "lora_name": adapter, "strength_model": 1.0},
        },
        "4": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": shift}},
        "5": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": low_unet}},
        "6": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["5", 0], "lora_name": low_lora, "strength_model": 1.0},
        },
        "7": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["6", 0], "lora_name": adapter, "strength_model": 1.0},
        },
        "8": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["7", 0], "shift": shift}},
        "9": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "wan", "device": "default"},
        },
        "10": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["9", 0]}},
        "12": {"class_type": "CLIPTextEncode", "inputs": {"text": NEGATIVE_PROMPT, "clip": ["9", 0]}},
        "13": {"class_type": "LoadImage", "inputs": {"image": image_name, "upload": "image"}},
        "14": {
            "class_type": "PainterI2V",
            "inputs": {
                "positive": ["11", 0],
                "negative": ["12", 0],
                "vae": ["10", 0],
                "width": width,
                "height": height,
                "length": length,
                "batch_size": 1,
                "motion_amplitude": motion,
                "start_image": ["13", 0],
            },
        },
        "15": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["4", 0],
                "add_noise": "enable",
                "noise_seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler,
                "scheduler": scheduler,
                "positive": ["14", 0],
                "negative": ["14", 1],
                "latent_image": ["14", 2],
                "start_at_step": 0,
                "end_at_step": boundary,
                "return_with_leftover_noise": "enable",
            },
        },
        "16": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["8", 0],
                "add_noise": "disable",
                "noise_seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler,
                "scheduler": scheduler,
                "positive": ["14", 0],
                "negative": ["14", 1],
                "latent_image": ["15", 0],
                "start_at_step": boundary,
                "end_at_step": steps,
                "return_with_leftover_noise": "disable",
            },
        },
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["10", 0]}},
        "18": {
            "class_type": "SaveImage",
            "inputs": {"images": ["17", 0], "filename_prefix": filename_prefix},
        },
    }


class ComfyUIVideoProvider:
    name = "comfyui"

    def __init__(self, ws: config.Workspace, settings: dict[str, Any] | None = None):
        self.ws = ws
        self.settings = settings or _settings(ws)
        root = Path(self.settings.get("root", "vendor/comfyui-portable/ComfyUI_windows_portable"))
        self.root = root if root.is_absolute() else ws.repo_root / root
        self.comfy = self.root / "ComfyUI"
        self.python = self.root / "python_embeded" / "python.exe"
        self.url = str(self.settings.get("url", "http://127.0.0.1:8188")).rstrip("/")
        self._process: subprocess.Popen[bytes] | None = None
        self._log = None

    def available(self) -> bool:
        return self.python.is_file() and (self.comfy / "main.py").is_file()

    def _server_up(self) -> bool:
        try:
            return httpx.get(f"{self.url}/system_stats", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            return False

    def _start_server(self) -> None:
        if self._server_up():
            return
        if not self.available():
            raise ComfyUIUnavailableError(f"ComfyUI portable not found at {self.root}")
        port = self.url.rsplit(":", 1)[-1]
        log_path = self.root / "comfyui.log"
        self._log = log_path.open("ab")
        command = [
            str(self.python),
            "-s",
            "ComfyUI/main.py",
            "--listen",
            "127.0.0.1",
            "--port",
            port,
            "--lowvram",
            "--reserve-vram",
            "0.3",
        ]
        logger.info("starting ComfyUI: %s", " ".join(command))
        self._process = subprocess.Popen(
            command,
            cwd=str(self.root),
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.time() + float(self.settings.get("startup_timeout", 240))
        while time.time() < deadline:
            if self._server_up():
                return
            if self._process.poll() is not None:
                raise ComfyUIUnavailableError("ComfyUI exited during startup; see comfyui.log")
            time.sleep(1.0)
        raise ComfyUIUnavailableError("ComfyUI did not become ready in time")

    def _prepare_input(self, base_img: Image.Image, width: int, height: int) -> str:
        sprite = base_img.convert("RGBA")
        target_h = int(height * 0.72)
        scale = max(1, target_h // max(1, sprite.height))
        big = sprite.resize((sprite.width * scale, sprite.height * scale), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (width, height), KEY_COLOR)
        x = (width - big.width) // 2
        y = height - big.height - int(height * 0.08)
        canvas.paste(big, (x, y), big)
        digest = hashlib.sha256(big.tobytes()).hexdigest()[:12]
        name = f"sfxg_{digest}.png"
        (self.comfy / "input").mkdir(parents=True, exist_ok=True)
        canvas.save(self.comfy / "input" / name)
        return name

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
        self._start_server()
        width = int(width or self.settings.get("width", 832))
        height = int(height or self.settings.get("height", 480))
        length = int(num_frames or self.settings.get("length", 45))
        length = max(5, ((length - 1) // 4) * 4 + 1)
        motion = float(self.settings.get("motion_amplitude", 1.15))
        image_name = self._prepare_input(base_img, width, height)
        prompt = (
            f"A pixel art game character, {ACTION_PROMPTS.get(action, action)}. "
            "Keep exactly the same pixel art design, silhouette, proportions, colours and props "
            "in every frame. Plain flat magenta background, locked camera, no zoom, no pan, "
            "no background details, no text."
        )
        workflow = build_workflow(self.settings, image_name, prompt, seed, width, height, length, motion)
        started = time.time()
        with _GPU_LOCK:
            response = httpx.post(f"{self.url}/prompt", json={"prompt": workflow}, timeout=60.0)
            if response.status_code != 200:
                raise ComfyUIUnavailableError(f"ComfyUI rejected the workflow: {response.text}")
            prompt_id = response.json()["prompt_id"]
            history: dict[str, Any] | None = None
            deadline = started + float(self.settings.get("generation_timeout", 3600))
            while history is None:
                if time.time() > deadline:
                    raise ComfyUIUnavailableError("ComfyUI generation timed out")
                time.sleep(2.0)
                payload = httpx.get(f"{self.url}/history/{prompt_id}", timeout=30.0).json()
                history = payload.get(prompt_id)
            if history.get("status", {}).get("status_str") == "error":
                raise ComfyUIUnavailableError(f"ComfyUI generation failed: {history.get('status')}")

        images: list[Image.Image] = []
        for entry in history.get("outputs", {}).get("18", {}).get("images", []):
            source = self.comfy / "output" / entry.get("subfolder", "") / entry.get("filename", "")
            if source.is_file():
                images.append(Image.open(source).convert("RGBA"))
        if not images:
            raise ComfyUIUnavailableError("ComfyUI produced no frames")
        logger.info("ComfyUI generated %s frames for %s in %.1fs", len(images), action, time.time() - started)
        return images

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": "comfyui",
            "model_id": "Wan-AI/Wan2.2-I2V-A14B (Q3_K_M GGUF)",
            "lora": "styly-agents/Wan2-2-pixel-animate",
            "license": "Apache-2.0",
            "fps": int(self.settings.get("fps", 16)),
            "width": int(self.settings.get("width", 832)),
            "height": int(self.settings.get("height", 480)),
            "length": int(self.settings.get("length", 45)),
            "motion_amplitude": float(self.settings.get("motion_amplitude", 1.15)),
        }

    def unload(self) -> None:
        try:
            httpx.post(
                f"{self.url}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=10.0,
            )
        except httpx.HTTPError:
            pass
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None
        if self._log is not None:
            self._log.close()
            self._log = None
