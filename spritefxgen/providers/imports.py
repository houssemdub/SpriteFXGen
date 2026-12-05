"""Import CC0/LPC sprite sheets: grid slicing, normalization, palette snapping, and attribution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from .. import config, db
from ..imaging.contactsheet import save_asset_previews
from ..imaging.normalize import normalize_sprite
from ..imaging.palette import palette_hash, parse_palette

if TYPE_CHECKING:
    pass


def slice_grid(image: Image.Image, cell_w: int, cell_h: int) -> list[tuple[int, int, Image.Image]]:
    """Slice an image into cell_w x cell_h grid tiles, skipping fully transparent ones."""
    src = image.convert("RGBA")
    w, h = src.size
    cols = w // cell_w
    rows = h // cell_h

    tiles: list[tuple[int, int, Image.Image]] = []
    for r in range(rows):
        for c in range(cols):
            box = (c * cell_w, r * cell_h, (c + 1) * cell_w, (r + 1) * cell_h)
            tile = src.crop(box)
            if tile.getbbox() is not None:
                tiles.append((c, r, tile))
    return tiles


def import_sheet(
    ws: config.Workspace,
    input_path: Path,
    grid: int = 16,
    target_size: int | None = None,
    license: str = "CC0",
    credit: str = "Kenney",
    kind: str = "still",
    anchor: str = "feet",
    prefix: str | None = None,
    outline: bool = False,
) -> list[db.Asset]:
    """Slice, palette-lock, and import a sprite pack into the workspace library."""
    resolved_input = Path(input_path).expanduser().resolve()
    if not resolved_input.is_file():
        raise FileNotFoundError(f"input sprite file not found: {resolved_input}")

    src_img = Image.open(resolved_input).convert("RGBA")
    pal_colors = ws.colors()
    pal_arr = parse_palette(pal_colors)
    pal_h = palette_hash(pal_colors)

    cfg = ws.load()
    target_sz = target_size or int(cfg.get("size", 32))
    base_prefix = config.slug(prefix or resolved_input.stem)

    if grid > 0:
        tiles = slice_grid(src_img, grid, grid)
    else:
        tiles = [(0, 0, src_img)]

    if not tiles:
        raise ValueError(f"no non-empty sprites found in {resolved_input.name}")

    conn = db.init_db(ws.db_path)
    imported: list[db.Asset] = []

    try:
        for idx, (col, row, tile_img) in enumerate(tiles):
            norm_img = normalize_sprite(
                tile_img,
                target_w=target_sz,
                target_h=target_sz,
                palette_colors=pal_arr,
                anchor=anchor,
                outline=outline,
            )

            aid = f"{base_prefix}-{idx:02d}" if len(tiles) > 1 else base_prefix
            aid = config.validate_asset_id(aid)

            asset_dir = ws.resolve("assets", aid)
            asset_dir.mkdir(parents=True, exist_ok=True)

            out_file = asset_dir / "00.png"
            norm_img.save(out_file)

            save_asset_previews([norm_img], asset_dir)

            meta = {
                "provider": "import",
                "source": resolved_input.name,
                "license": license,
                "credit": credit,
                "grid": grid,
                "col": col,
                "row": row,
                "size": target_sz,
                "anchor": anchor,
                "palette_id": "master",
                "palette_hash": pal_h,
            }

            existing = db.get_asset(conn, aid)
            if existing is None:
                new_asset = db.Asset(
                    id=aid,
                    kind=kind,
                    name=f"{base_prefix} #{idx:02d}" if len(tiles) > 1 else base_prefix,
                    status="review",
                    w=target_sz,
                    h=target_sz,
                    anchor=anchor,
                    palette_id="master",
                    provider="import",
                    meta_json=json.dumps(meta),
                    path=f"assets/{aid}",
                )
                db.insert_asset(conn, new_asset)
            else:
                db.update_asset(
                    conn,
                    aid,
                    status="review",
                    meta_json=json.dumps(meta),
                    w=target_sz,
                    h=target_sz,
                )

            asset = db.get_asset(conn, aid)
            if asset is not None:
                imported.append(asset)

        return imported
    finally:
        conn.close()
