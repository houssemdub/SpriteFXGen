"""Run the Wan 2.2 I2V-A14B + Wan2-2-pixel-animate LoRA graph on local ComfyUI.

ComfyUI is started separately (portable build, 127.0.0.1:8188). This script prepares the
input image, submits the API workflow, polls history, and writes the generated frames plus a
timing/VRAM report.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
COMFY = ROOT / "vendor" / "comfyui-portable" / "ComfyUI_windows_portable" / "ComfyUI"
COMFY_INPUT = COMFY / "input"
COMFY_OUTPUT = COMFY / "output"
API = "http://127.0.0.1:8188"
KEY = (255, 0, 255)

NEGATIVE = (
    "blurry, smooth 3d render, realistic, photographic, morphing, melting, dissolving, "
    "rotation, turning around, changing shape, changing colours, colour bleeding, "
    "background details, scenery, shadows, floor, extra limbs, duplicated limbs, text, "
    "watermark, letters, flicker, noise, purple fringes, pink fringes"
)


def prepare_input(sprite_path: Path, name: str, width: int, height: int) -> str:
    sprite = Image.open(sprite_path).convert("RGBA")
    target_h = int(height * 0.72)
    scale = max(1, target_h // max(1, sprite.height))
    big = sprite.resize((sprite.width * scale, sprite.height * scale), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (width, height), KEY)
    x = (width - big.width) // 2
    y = height - big.height - int(height * 0.08)
    canvas.paste(big, (x, y), big)
    COMFY_INPUT.mkdir(parents=True, exist_ok=True)
    canvas.save(COMFY_INPUT / name)
    return name


def workflow(
    image_name: str,
    prompt: str,
    seed: int,
    width: int,
    height: int,
    length: int,
    motion: float,
) -> dict:
    return {
        "1": {
            "class_type": "UnetLoaderGGUF",
            "inputs": {"unet_name": "wan2.2_i2v_high_noise_14B_Q3_K_M.gguf"},
        },
        "2": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                "strength_model": 1.0,
            },
        },
        "3": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["2", 0],
                "lora_name": "wan2.2_animate_adapter_model.safetensors",
                "strength_model": 1.0,
            },
        },
        "4": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": 5.0}},
        "5": {
            "class_type": "UnetLoaderGGUF",
            "inputs": {"unet_name": "wan2.2_i2v_low_noise_14B_Q3_K_M.gguf"},
        },
        "6": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["5", 0],
                "lora_name": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                "strength_model": 1.0,
            },
        },
        "7": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["6", 0],
                "lora_name": "wan2.2_animate_adapter_model.safetensors",
                "strength_model": 1.0,
            },
        },
        "8": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["7", 0], "shift": 5.0}},
        "9": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "type": "wan",
                "device": "default",
            },
        },
        "10": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["9", 0]}},
        "12": {"class_type": "CLIPTextEncode", "inputs": {"text": NEGATIVE, "clip": ["9", 0]}},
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
                "steps": 4,
                "cfg": 1.1,
                "sampler_name": "ddim",
                "scheduler": "simple",
                "positive": ["14", 0],
                "negative": ["14", 1],
                "latent_image": ["14", 2],
                "start_at_step": 0,
                "end_at_step": 2,
                "return_with_leftover_noise": "enable",
            },
        },
        "16": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["8", 0],
                "add_noise": "disable",
                "noise_seed": seed,
                "steps": 4,
                "cfg": 1.1,
                "sampler_name": "ddim",
                "scheduler": "simple",
                "positive": ["14", 0],
                "negative": ["14", 1],
                "latent_image": ["15", 0],
                "start_at_step": 2,
                "end_at_step": 4,
                "return_with_leftover_noise": "disable",
            },
        },
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["10", 0]}},
        "18": {
            "class_type": "SaveImage",
            "inputs": {"images": ["17", 0], "filename_prefix": "wan14b_pixel"},
        },
    }


class VramSampler(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.wait(2.0):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                value = int(out.stdout.strip().splitlines()[0])
                self.peak = max(self.peak, value)
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sprite", default="project/assets/banana-knight/00.png")
    parser.add_argument("--image-name", default="spritefxgen_input.png")
    parser.add_argument("--out", default="experiments/wan14b_spike/out/banana_walk")
    parser.add_argument(
        "--prompt",
        default=(
            "A pixel art banana knight character with dark sunglasses and a huge grin, holding a "
            "vertical grey sword, walking in place. Keep exactly the same pixel art design, colours, "
            "silhouette, proportions and sword in every frame. Plain flat magenta background, "
            "locked front camera, no zoom, no pan, no text."
        ),
    )
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--length", type=int, default=45)
    parser.add_argument("--motion", type=float, default=1.15)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    image_name = prepare_input(ROOT / args.sprite, args.image_name, args.width, args.height)

    try:
        httpx.get(f"{API}/system_stats", timeout=5.0)
    except httpx.HTTPError as exc:
        raise SystemExit(f"ComfyUI is not running at {API}: {exc}") from exc

    sampler = VramSampler()
    sampler.start()
    started = time.time()
    payload = {
        "prompt": workflow(
            image_name,
            args.prompt,
            args.seed,
            args.width,
            args.height,
            args.length,
            args.motion,
        )
    }
    response = httpx.post(f"{API}/prompt", json=payload, timeout=60.0)
    if response.status_code != 200:
        raise SystemExit(f"prompt rejected: {response.status_code} {response.text}")
    prompt_id = response.json()["prompt_id"]
    print("queued", prompt_id, flush=True)

    history = None
    while history is None:
        time.sleep(2.0)
        hist = httpx.get(f"{API}/history/{prompt_id}", timeout=30.0).json()
        history = hist.get(prompt_id)
    finished = time.time()
    sampler.stop.set()

    outputs = history.get("outputs", {}).get("18", {}).get("images", [])
    saved: list[str] = []
    for entry in outputs:
        filename = entry.get("filename", "")
        source = COMFY_OUTPUT / entry.get("subfolder", "") / filename
        target = out_dir / filename
        if source.is_file():
            shutil.copy2(source, target)
            saved.append(target.name)
    report = {
        "prompt_id": prompt_id,
        "seconds": round(finished - started, 1),
        "peak_vram_mb": sampler.peak,
        "frames": len(saved),
        "outputs": saved,
        "status": history.get("status", {}),
        "workflow": {
            "width": args.width,
            "height": args.height,
            "length": args.length,
            "motion_amplitude": args.motion,
            "seed": args.seed,
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
