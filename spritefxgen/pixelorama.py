"""Pixelorama integration: binary discovery, headless spritesheet export, and re-import roundtrip."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from . import config, db
from .imaging.contactsheet import save_asset_previews
from .imaging.normalize import normalize_sprite
from .imaging.palette import parse_palette

if TYPE_CHECKING:
    pass

_CANDIDATE_BINARIES = [
    "Pixelorama",
    "pixelorama",
    "Pixelorama.exe",
    "Pixelorama.x86_64",
    "pixelorama.x86_64",
]


class PixeloramaError(RuntimeError):
    """Raised when Pixelorama execution fails or cannot be found."""


def find_pixelorama(ws: config.Workspace | None = None) -> str | None:
    """Locate Pixelorama binary from project.json or system PATH."""
    if ws is not None and ws.exists():
        cfg = ws.load()
        configured = cfg.get("pixelorama")
        if configured:
            p = Path(configured).expanduser()
            if p.is_file():
                return str(p.resolve())
            found = shutil.which(str(configured))
            if found:
                return found

    for candidate in _CANDIDATE_BINARIES:
        found = shutil.which(candidate)
        if found:
            return found
    return None


def export_headless_pxo(
    pixelorama_bin: str,
    pxo_path: Path,
    output_png: Path,
) -> subprocess.CompletedProcess[str]:
    """Execute Pixelorama headless export to generate a PNG spritesheet and JSON from a .pxo project."""
    if not shutil.which(pixelorama_bin) and not Path(pixelorama_bin).is_file():
        raise PixeloramaError(f"Pixelorama binary not found: {pixelorama_bin}")

    cmd = [
        pixelorama_bin,
        "--headless",
        "--quit",
        "--",
        "--spritesheet",
        "--json",
        "-o",
        str(output_png),
        str(pxo_path),
    ]
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )


def reimport_pixelorama(
    ws: config.Workspace,
    asset_id: str,
    edited_png: Path,
    variant: int = 0,
) -> db.Asset:
    """Normalize and update an asset from an externally edited / exported Pixelorama image."""
    aid = config.validate_asset_id(asset_id)
    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, aid)
    if asset is None:
        conn.close()
        raise ValueError(f"asset not found: {aid}")

    edited_path = Path(edited_png).expanduser().resolve()
    if not edited_path.is_file():
        conn.close()
        raise FileNotFoundError(f"edited image not found: {edited_path}")

    raw_img = Image.open(edited_path).convert("RGBA")
    pal_arr = parse_palette(ws.colors())

    norm_img = normalize_sprite(
        raw_img,
        target_w=asset.w,
        target_h=asset.h,
        palette_colors=pal_arr,
        anchor=asset.anchor,
    )

    asset_dir = ws.resolve(asset.path)
    out_file = asset_dir / f"{variant:02d}.png"
    norm_img.save(out_file)

    # Re-generate previews
    save_asset_previews([norm_img], asset_dir)

    # Reset status to review for human approval
    db.update_asset(conn, aid, status="review")
    final_asset = db.get_asset(conn, aid)
    conn.close()
    if final_asset is None:
        raise RuntimeError(f"failed to reload asset: {aid}")
    return final_asset
