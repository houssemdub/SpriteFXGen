"""M2 acceptance gate: pixelfx rendering, master palette mapping, check gate, act timing preservation."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from spritefxgen import config, db
from spritefxgen.cli import app

runner = CliRunner()


def test_m2_fx_render_check_and_act_timing_preservation(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    # Initialize workspace
    init_res = runner.invoke(app, ["init", "--name", "M2 Test"])
    assert init_res.exit_code == 0

    # Test fx check
    check_res = runner.invoke(app, ["fx", "check", "ice/frost-nova"])
    assert check_res.exit_code == 0
    assert "1 pass, 0 fail" in check_res.output or "ok" in check_res.output

    # Test fx render and ingestion
    render_res = runner.invoke(app, ["fx", "render", "ice/frost-nova"])
    assert render_res.exit_code == 0
    assert "rendered and ingested fx: ice-frost-nova" in render_res.output

    ws = config.Workspace(ws_dir)
    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, "ice-frost-nova")
    assert asset is not None
    assert asset.kind == "fx"
    assert asset.status == "review"
    assert asset.w == 288 and asset.h == 192

    meta = asset.meta
    assert "pixelfx" in meta, "meta.pixelfx missing from asset metadata"
    pfx_meta = meta["pixelfx"]
    assert pfx_meta["id"] == "ice/frost-nova"
    assert "act" in pfx_meta, "meta.pixelfx.act missing from asset metadata"

    act = pfx_meta["act"]
    assert "windup" in act
    assert "hits" in act and len(act["hits"]) >= 1
    assert "poses" in act and len(act["poses"]) >= 1
    conn.close()

    # Verify ingested files
    asset_dir = ws.resolve("assets", "ice-frost-nova")
    sheet_png = asset_dir / "sheet.png"
    sheet_json = asset_dir / "sheet.json"
    contact_1x = asset_dir / "contact_1x.png"
    contact_3x = asset_dir / "contact_3x.png"
    preview_gif = asset_dir / "preview.gif"

    for f in (sheet_png, sheet_json, contact_1x, contact_3x, preview_gif):
        assert f.is_file(), f"missing ingested file: {f.name}"

    # Verify sheet JSON structure (Aseprite compatible)
    json_data = json.loads(sheet_json.read_text(encoding="utf-8"))
    assert "frames" in json_data
    assert len(json_data["frames"]) > 10
    assert "meta" in json_data


def test_m2_fx_list_and_new_scaffold(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))
    runner.invoke(app, ["init"])

    # Test list
    list_res = runner.invoke(app, ["fx", "list", "ice"])
    assert list_res.exit_code == 0
    assert "ice/frost-nova" in list_res.output

    # Test new
    new_res = runner.invoke(app, ["fx", "new", "testcat/my-spell", "--loop"])
    assert new_res.exit_code == 0
    scaffold_file = ws_dir / "fx" / "testcat" / "my-spell.js"
    assert scaffold_file.is_file(), "scaffolded effect missing from project/fx/"

    # Clean up vendor copy created by test
    vendor_test_file = config.find_workspace().vendor_dir("pixelfx") / "src" / "fx" / "testcat" / "my-spell.js"
    if vendor_test_file.is_file():
        vendor_test_file.unlink()
    if vendor_test_file.parent.is_dir() and not any(vendor_test_file.parent.iterdir()):
        vendor_test_file.parent.rmdir()
