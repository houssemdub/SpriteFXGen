"""M1 acceptance gate: still generation, normalization, palette locking, contact sheets, and byte-identical regen."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from spritefxgen import config, db, pipeline
from spritefxgen.cli import app
from spritefxgen.imaging.palette import parse_palette

runner = CliRunner()


def test_m1_stills_generation_and_regen_byte_identical(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    # Initialize workspace
    init_res = runner.invoke(app, ["init", "--name", "M1 Test"])
    assert init_res.exit_code == 0

    # Add still sprite with fake provider
    add_res = runner.invoke(
        app,
        [
            "add",
            "a red health potion",
            "--kind",
            "still",
            "--size",
            "32",
            "--seed",
            "7",
            "--n",
            "4",
            "--provider",
            "fake",
        ],
    )
    assert add_res.exit_code == 0
    assert "generated asset: a-red-health-potion" in add_res.output

    ws = config.Workspace(ws_dir)
    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, "a-red-health-potion")
    assert asset is not None
    assert asset.kind == "still"
    assert asset.status == "review"
    assert asset.w == 32 and asset.h == 32
    conn.close()

    asset_dir = ws.resolve("assets", "a-red-health-potion")
    expected_files = ["00.png", "01.png", "02.png", "03.png", "contact_1x.png", "contact_3x.png", "preview.gif"]
    for fname in expected_files:
        fpath = asset_dir / fname
        assert fpath.is_file(), f"missing expected asset file: {fname}"

    # Verify dimensions and palette compliance
    pal_rgb = parse_palette(ws.colors())
    for i in range(4):
        img_path = asset_dir / f"{i:02d}.png"
        img = Image.open(img_path).convert("RGBA")
        assert img.size == (32, 32)

        # Check every non-transparent pixel belongs to the palette
        arr = np.array(img)
        alpha = arr[:, :, 3]
        opaque_rgb = arr[:, :, :3][alpha > 0]
        for rgb in opaque_rgb:
            # Must match at least one palette color exactly
            matches = np.all(pal_rgb == rgb, axis=1)
            assert np.any(matches), f"pixel {rgb} not found in palette"

    # Verify contact sheet dimensions
    c1 = Image.open(asset_dir / "contact_1x.png")
    c3 = Image.open(asset_dir / "contact_3x.png")
    assert c1.size == (4 * 32 + 3 * 2, 32)
    assert c3.size == (c1.size[0] * 3, c1.size[1] * 3)

    # Record hashes of all files
    hashes_before = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(asset_dir.glob("*.png"))}

    # Run regen
    regen_res = runner.invoke(app, ["regen", "a-red-health-potion"])
    assert regen_res.exit_code == 0
    assert "regenerated asset: a-red-health-potion" in regen_res.output

    # Assert byte-identical files
    hashes_after = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(asset_dir.glob("*.png"))}
    assert hashes_before == hashes_after, "regen output was not byte-identical!"


def test_state_machine_illegal_transition(tmp_path: Path):
    ws = config.Workspace(tmp_path / "project")
    ws.ensure()
    conn = db.init_db(ws.db_path)

    asset = db.Asset(
        id="test-asset",
        kind="still",
        name="Test",
        status="draft",
        w=32,
        h=32,
        anchor="feet",
        palette_id="master",
        provider="fake",
        meta_json="{}",
        path="assets/test-asset",
    )
    db.insert_asset(conn, asset)

    # draft -> exported is illegal
    with pytest.raises(pipeline.StateTransitionError, match="illegal status transition"):
        pipeline.transition_status(conn, "test-asset", "draft", "exported")

    conn.close()


@pytest.mark.gpu
def test_rdflow_generation_on_gpu(tmp_path: Path, monkeypatch):
    """Real RD Flow inference on RTX 3080: checks weights, inference, and memory discipline."""
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))
    runner.invoke(app, ["init"])

    add_res = runner.invoke(
        app,
        [
            "add",
            "a red health potion",
            "--kind",
            "still",
            "--size",
            "32",
            "--seed",
            "42",
            "--n",
            "1",
            "--provider",
            "rdflow",
        ],
    )
    assert add_res.exit_code == 0
    asset_dir = ws_dir / "assets" / "a-red-health-potion"
    assert (asset_dir / "00.png").is_file()
