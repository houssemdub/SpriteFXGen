"""Contact sheet generation (1x, 3x) and animated preview GIF."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import Image


def make_contact_sheet(
    images: Sequence[Image.Image],
    pad: int = 2,
    scale: int = 1,
) -> Image.Image:
    """Combine images into a horizontal contact sheet with nearest-neighbor scaling."""
    if not images:
        raise ValueError("no images to arrange")

    w, h = images[0].size
    n = len(images)
    total_w = n * w + (n - 1) * pad
    sheet = Image.new("RGBA", (total_w, h), (0, 0, 0, 0))

    x = 0
    for img in images:
        sheet.paste(img, (x, 0), img)
        x += w + pad

    if scale > 1:
        sheet = sheet.resize((total_w * scale, h * scale), resample=Image.Resampling.NEAREST)

    return sheet


def make_preview_gif(
    images: Sequence[Image.Image],
    duration_ms: int = 250,
    scale: int = 2,
) -> Image.Image:
    """Create an animated GIF cycling through images."""
    if not images:
        raise ValueError("no images for preview GIF")

    scaled = [
        img.resize((img.width * scale, img.height * scale), resample=Image.Resampling.NEAREST).convert("RGBA")
        for img in images
    ]
    return scaled[0]


def save_gif(
    images: Sequence[Image.Image],
    out_path: Path,
    duration_ms: int | Sequence[int] = 100,
    scale: int = 2,
) -> Path:
    """Save an animated GIF from a sequence of images.

    ``duration_ms`` may be one value for every frame or a per-frame sequence,
    which lets anticipation/impact frames hold longer than the rest.
    """
    if not images:
        raise ValueError("no images to save GIF")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scaled = [
        img.resize((img.width * scale, img.height * scale), resample=Image.Resampling.NEAREST).convert("RGBA")
        for img in images
    ]
    if isinstance(duration_ms, int):
        durations: int | list[int] = duration_ms
    else:
        durations = [int(d) for d in duration_ms]
        if len(durations) != len(scaled):
            durations = durations[0] if durations else 100
    if len(scaled) == 1:
        scaled[0].save(out_path, format="GIF")
    else:
        scaled[0].save(
            out_path,
            format="GIF",
            save_all=True,
            append_images=scaled[1:],
            duration=durations,
            loop=0,
            disposal=2,
        )
    return out_path


def save_asset_previews(
    images: Sequence[Image.Image],
    out_dir: Path,
    gif_duration_ms: int = 250,
) -> tuple[Path, Path, Path]:
    """Generate and save contact_1x.png, contact_3x.png, and preview.gif in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    c1 = make_contact_sheet(images, scale=1)
    c3 = make_contact_sheet(images, scale=3)

    c1_path = out_dir / "contact_1x.png"
    c3_path = out_dir / "contact_3x.png"
    gif_path = out_dir / "preview.gif"

    c1.save(c1_path)
    c3.save(c3_path)

    # Save animated GIF using Pillow
    scaled = [
        img.resize((img.width * 2, img.height * 2), resample=Image.Resampling.NEAREST).convert("RGBA") for img in images
    ]
    if len(scaled) == 1:
        scaled[0].save(gif_path, format="GIF")
    else:
        scaled[0].save(
            gif_path,
            format="GIF",
            save_all=True,
            append_images=scaled[1:],
            duration=gif_duration_ms,
            loop=0,
            disposal=2,
        )

    return c1_path, c3_path, gif_path
