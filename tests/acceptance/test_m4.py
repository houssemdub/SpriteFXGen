"""M4 acceptance gate: atlas packing (Aseprite json-hash), Phaser/Godot compatibility, and CREDITS.md."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from spritefxgen import config, db
from spritefxgen.cli import app
from spritefxgen.server import app as fastapi_app

runner = CliRunner()
client = TestClient(fastapi_app)


def test_m4_atlas_export_cli(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    # Initialize workspace
    init_res = runner.invoke(app, ["init"])
    assert init_res.exit_code == 0

    # Add still sprite
    add_res = runner.invoke(
        app,
        ["add", "red health potion", "--kind", "still", "--size", "32", "--provider", "fake"],
    )
    assert add_res.exit_code == 0

    # Render fx sprite
    render_res = runner.invoke(app, ["fx", "render", "ice/frost-nova"])
    assert render_res.exit_code == 0

    # Human approval gate
    app_potion = runner.invoke(app, ["approve", "red-health-potion", "--note", "ready for game"])
    assert app_potion.exit_code == 0
    app_fx = runner.invoke(app, ["approve", "ice-frost-nova", "--note", "frost nova approved"])
    assert app_fx.exit_code == 0

    # Export atlas
    export_res = runner.invoke(app, ["export", "--atlas", "game", "--padding", "2", "--extrude"])
    assert export_res.exit_code == 0
    assert "exported atlas: game" in export_res.output

    ws = config.Workspace(ws_dir)
    conn = db.init_db(ws.db_path)

    # 1. Output files exist
    atlas_png = ws.resolve("atlases", "game.png")
    atlas_json = ws.resolve("atlases", "game.json")
    credits_md = ws.resolve("CREDITS.md")
    atlas_credits = ws.resolve("atlases", "CREDITS.md")

    assert atlas_png.is_file(), "game.png missing"
    assert atlas_json.is_file(), "game.json missing"
    assert credits_md.is_file(), "CREDITS.md missing in root"
    assert atlas_credits.is_file(), "CREDITS.md missing in atlases/"

    # 2. Check PNG image integrity and power-of-two dimensions
    img = Image.open(atlas_png)
    assert img.mode == "RGBA"
    w, h = img.size
    # Power of two verification
    assert (w & (w - 1)) == 0, f"width {w} is not a power of two"
    assert (h & (h - 1)) == 0, f"height {h} is not a power of two"

    # 3. Aseprite json-hash format verification (Godot / Phaser loadable)
    data = json.loads(atlas_json.read_text(encoding="utf-8"))
    assert "frames" in data and isinstance(data["frames"], dict), "frames must be an Aseprite json-hash object"
    assert "meta" in data and isinstance(data["meta"], dict)

    frames = data["frames"]
    assert "red-health-potion" in frames
    assert "ice-frost-nova 0" in frames

    # Verify frame geometry strictly within atlas dimensions
    for fid, f in frames.items():
        assert "frame" in f
        rect = f["frame"]
        rx, ry, rw, rh = rect["x"], rect["y"], rect["w"], rect["h"]
        assert rx >= 0 and ry >= 0
        assert rx + rw <= w, f"frame {fid} exceeds atlas width"
        assert ry + rh <= h, f"frame {fid} exceeds atlas height"
        assert f.get("rotated") is False
        assert f.get("trimmed") is False
        assert "spriteSourceSize" in f
        assert "sourceSize" in f
        assert "duration" in f
        assert "pivot" in f
        assert "x" in f["pivot"] and "y" in f["pivot"]

    # Verify extrusion: 1px border around inner frame matches edge pixels
    potion_rect = frames["red-health-potion"]["frame"]
    px, py = potion_rect["x"], potion_rect["y"]
    # Because of extrude, pixel at px-1, py should match pixel at px, py
    assert img.getpixel((px - 1, py)) == img.getpixel((px, py))
    assert img.getpixel((px, py - 1)) == img.getpixel((px, py))

    # Verify meta.frameTags
    meta = data["meta"]
    assert meta["image"] == "game.png"
    assert meta["format"] == "RGBA8888"
    assert meta["size"]["w"] == w and meta["size"]["h"] == h
    assert "frameTags" in meta
    tag_names = {t["name"] for t in meta["frameTags"]}
    assert "red-health-potion" in tag_names
    assert "ice-frost-nova" in tag_names

    # 4. Status transition verification: approved -> exported
    potion_asset = db.get_asset(conn, "red-health-potion")
    assert potion_asset is not None and potion_asset.status == "exported"
    fx_asset = db.get_asset(conn, "ice-frost-nova")
    assert fx_asset is not None and fx_asset.status == "exported"

    # 5. Database atlases table verification
    atlas_row = db.get_atlas(conn, "game")
    assert atlas_row is not None
    assert atlas_row["png_path"] == "atlases/game.png"
    assert atlas_row["json_path"] == "atlases/game.json"
    conn.close()

    # 6. CREDITS.md content & Golden Rule 1 verification
    credits_content = credits_md.read_text(encoding="utf-8")
    assert "PixelFX" in credits_content
    assert "MIT License" in credits_content
    assert "Retro Diffusion" in credits_content
    assert "No AI Training" in credits_content
    assert "red-health-potion" in credits_content
    assert "ice-frost-nova" in credits_content

    # Assert no forbidden vendor/model files in atlases/
    for item in ws.resolve("atlases").rglob("*"):
        if item.is_file():
            assert item.suffix.lower() not in {".safetensors", ".bin", ".pt", ".onnx", ".ckpt"}
            assert item.suffix.lower() not in {".js", ".mjs", ".ts", ".py"}
            assert item.suffix.lower() not in {".ttf", ".otf", ".woff"}


def test_m4_atlas_export_api(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    runner.invoke(app, ["init"])
    runner.invoke(
        app,
        ["add", "iron sword", "--kind", "still", "--size", "32", "--provider", "fake"],
    )
    runner.invoke(app, ["approve", "iron-sword"])

    # API export
    resp_export = client.post("/api/export", json={"atlas": "items", "padding": 2, "extrude": True})
    assert resp_export.status_code == 200
    res_data = resp_export.json()
    assert res_data["status"] == "ok"
    assert res_data["atlas"] == "items"
    assert res_data["assets_exported"] == 1
    assert res_data["frames_count"] == 1

    # API list atlases
    resp_list = client.get("/api/atlases")
    assert resp_list.status_code == 200
    atlases = resp_list.json()
    assert len(atlases) == 1
    assert atlases[0]["name"] == "items"

    # API get atlas by name
    resp_get = client.get("/api/atlases/items")
    assert resp_get.status_code == 200
    assert resp_get.json()["name"] == "items"

    # API fetch static atlas png & json
    resp_png = client.get("/atlases/items.png")
    assert resp_png.status_code == 200
    assert resp_png.headers["content-type"] == "image/png"

    resp_json = client.get("/atlases/items.json")
    assert resp_json.status_code == 200
    assert "application/json" in resp_json.headers["content-type"]
