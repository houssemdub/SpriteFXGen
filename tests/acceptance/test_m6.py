"""M6 acceptance gate: CC0/LPC sprite pack import, grid slicing, normalization, and attribution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from spritefxgen import config, db
from spritefxgen.cli import app

runner = CliRunner()


def make_test_pack_png(path: Path) -> Path:
    """Create a 32x32 PNG with 3 non-empty 16x16 quadrants and 1 empty transparent quadrant."""
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    # Quadrant 0 (top-left): Red block
    arr[2:14, 2:14] = [230, 40, 40, 255]
    # Quadrant 1 (top-right): Blue block
    arr[2:14, 18:30] = [40, 100, 230, 255]
    # Quadrant 2 (bottom-left): Green block
    arr[18:30, 2:14] = [40, 200, 80, 255]
    # Quadrant 3 (bottom-right): completely transparent

    img = Image.fromarray(arr, mode="RGBA")
    img.save(path)
    return path


def test_m6_import_grid_slicing_and_attribution(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    # Initialize workspace
    init_res = runner.invoke(app, ["init"])
    assert init_res.exit_code == 0

    # Create test sprite sheet pack
    pack_file = tmp_path / "pack.png"
    make_test_pack_png(pack_file)

    # Run sfxg import
    import_res = runner.invoke(
        app,
        [
            "import",
            str(pack_file),
            "--grid",
            "16",
            "--license",
            "CC0",
            "--credit",
            "Kenney",
        ],
    )
    assert import_res.exit_code == 0
    assert 'imported 3 assets from pack.png (credited to "Kenney" [CC0])' in import_res.output

    ws = config.Workspace(ws_dir)
    conn = db.init_db(ws.db_path)

    # 1. Verify 3 assets created and in review status
    assets = db.list_assets(conn)
    assert len(assets) == 3
    for a in assets:
        assert a.id.startswith("pack-")
        assert a.kind == "still"
        assert a.status == "review"
        assert a.w == 32 and a.h == 32
        assert a.provider == "import"

        # Verify metadata
        meta = a.meta
        assert meta["license"] == "CC0"
        assert meta["credit"] == "Kenney"
        assert meta["source"] == "pack.png"

        # Verify preview files exist
        adir = ws.resolve("assets", a.id)
        assert (adir / "00.png").is_file()
        assert (adir / "contact_1x.png").is_file()
        assert (adir / "contact_3x.png").is_file()
        assert (adir / "preview.gif").is_file()

        # Verify palette lock: all pixels in 00.png match master palette
        img = Image.open(adir / "00.png").convert("RGBA")
        master_colors = {c.lower() for c in ws.colors()}
        img_arr = np.array(img)
        opaque_mask = img_arr[:, :, 3] > 0
        opaque_rgb = img_arr[opaque_mask][:, :3]
        for rgb in opaque_rgb:
            hex_val = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            assert hex_val in master_colors, f"color {hex_val} not in master palette"

    # 2. Approve one imported asset and export to verify CREDITS.md row
    app_res = runner.invoke(app, ["approve", "pack-00"])
    assert app_res.exit_code == 0

    export_res = runner.invoke(app, ["export", "--atlas", "game"])
    assert export_res.exit_code == 0

    credits_content = ws.resolve("CREDITS.md").read_text(encoding="utf-8")
    assert "| `pack-00` | still | import | CC0 | Kenney |" in credits_content

    conn.close()
