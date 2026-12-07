"""Probe: does Wan 2.2 TI2V-5B load and generate one short clip on this 10GB budget?

Run from the repo root. Writes PNG frames + a JSON report under experiments/wan_spike/probe/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

KEY = (255, 0, 255)


def build_input(sprite_path: Path, size: int) -> Image.Image:
    sprite = Image.open(sprite_path).convert("RGBA")
    scale = max(1, int(size * 0.55 / max(sprite.width, sprite.height)))
    big = sprite.resize((sprite.width * scale, sprite.height * scale), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (size, size), KEY)
    canvas.paste(big, ((size - big.width) // 2, size - big.height - size // 8), big)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="vendor/wan2.2-ti2v-5b")
    parser.add_argument("--sprite", default="project/assets/ember-fox/00.png")
    parser.add_argument("--out", default="experiments/wan_spike/probe")
    parser.add_argument("--size", type=int, default=480)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.cuda.reset_peak_memory_stats()

    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    for method in ("enable_vae_slicing", "enable_vae_tiling"):
        if hasattr(pipe, method):
            getattr(pipe, method)()
    loaded = time.time()

    image = build_input(Path(args.sprite), args.size)
    prompt = (
        "A four-legged ember fox shown from the side, facing to the right, walking in place "
        "against a plain flat magenta background. Locked side camera, no zoom, no text, "
        "consistent shape, crisp edges, the whole animal visible with margin on every side."
    )
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    result = pipe(
        image=image,
        prompt=prompt,
        negative_prompt="blurry, text, watermark, scenery, camera movement, zoom, extra limbs, deformed",
        height=args.size,
        width=args.size,
        num_frames=args.frames,
        num_inference_steps=args.steps,
        guidance_scale=5.0,
        generator=generator,
        output_type="pil",
    ).frames[0]
    generated = time.time()

    for index, frame in enumerate(result):
        frame.save(out_dir / f"{index:03d}.png")
    report = {
        "model": args.model,
        "sprite": args.sprite,
        "size": args.size,
        "frames": len(result),
        "steps": args.steps,
        "seed": args.seed,
        "load_seconds": round(loaded - started, 1),
        "generate_seconds": round(generated - loaded, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "frame_sizes": [list(frame.size) for frame in result[:2]],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
