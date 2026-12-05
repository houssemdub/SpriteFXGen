"""M7 acceptance gate: batch queue execution with job logging, Pixelorama roundtrip, and CLI docs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from spritefxgen import config, db, pixelorama
from spritefxgen.cli import app

runner = CliRunner()


def test_m7_batch_queue_with_job_logging(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    runner.invoke(app, ["init"])

    # Create manifest
    manifest_file = tmp_path / "manifest.json"
    manifest_data = {
        "assets": [
            {"prompt": "emerald ring", "size": 32, "seed": 10},
            {"prompt": "sapphire pendant", "size": 32, "seed": 11},
        ]
    }
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

    # Run batch
    batch_res = runner.invoke(app, ["batch", str(manifest_file), "--provider", "fake"])
    assert batch_res.exit_code == 0
    assert "batch completed successfully: 2 assets generated" in batch_res.output

    ws = config.Workspace(ws_dir)
    conn = db.init_db(ws.db_path)

    # Verify assets exist
    emerald = db.get_asset(conn, "emerald-ring")
    sapphire = db.get_asset(conn, "sapphire-pendant")
    assert emerald is not None and sapphire is not None
    assert emerald.status == "review" and sapphire.status == "review"

    # Verify jobs table logging
    jobs = db.list_jobs(conn)
    assert len(jobs) >= 2
    job_asset_ids = {j["asset_id"] for j in jobs}
    assert "emerald-ring" in job_asset_ids
    assert "sapphire-pendant" in job_asset_ids
    for j in jobs:
        assert j["state"] == "completed"
    conn.close()


def test_m7_pixelorama_integration_and_roundtrip(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    runner.invoke(app, ["init"])
    runner.invoke(
        app,
        ["add", "wooden staff", "--kind", "still", "--size", "32", "--provider", "fake"],
    )

    ws = config.Workspace(ws_dir)
    conn = db.init_db(ws.db_path)

    # Approve first
    runner.invoke(app, ["approve", "wooden-staff"])
    asset = db.get_asset(conn, "wooden-staff")
    assert asset.status == "approved"

    # Create edited external image
    edited_file = tmp_path / "edited_staff.png"
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    arr[4:28, 14:18] = [180, 110, 60, 255]  # Wood brown
    Image.fromarray(arr, mode="RGBA").save(edited_file)

    # Test re-import
    reimport_res = runner.invoke(app, ["edit", "wooden-staff", "--reimport", str(edited_file)])
    assert reimport_res.exit_code == 0
    assert "reimported and normalized asset: wooden-staff [review]" in reimport_res.output

    # Status reset to review for re-approval
    reloaded = db.get_asset(conn, "wooden-staff")
    assert reloaded.status == "review"

    # Verify palette lock applied to reimported sprite
    out_img = Image.open(ws.resolve("assets", "wooden-staff", "00.png")).convert("RGBA")
    master_colors = {c.lower() for c in ws.colors()}
    out_arr = np.array(out_img)
    opaque = out_arr[out_arr[:, :, 3] > 0][:, :3]
    for rgb in opaque:
        hex_val = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
        assert hex_val in master_colors

    # Test headless command validation
    import pytest

    with pytest.raises(pixelorama.PixeloramaError):
        pixelorama.export_headless_pxo("pixelorama_mock_nonexistent", Path("in.pxo"), Path("out.png"))

    # Test argument construction when monkeypatched
    recorded_cmd = []

    def fake_run(cmd, **kwargs):
        recorded_cmd.extend(cmd)
        import subprocess

        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(pixelorama.shutil, "which", lambda x: "/usr/bin/pixelorama")
    monkeypatch.setattr(pixelorama.subprocess, "run", fake_run)
    res = pixelorama.export_headless_pxo("pixelorama", Path("in.pxo"), Path("out.png"))
    assert res.returncode == 0
    assert recorded_cmd == [
        "pixelorama",
        "--headless",
        "--quit",
        "--",
        "--spritesheet",
        "--json",
        "-o",
        "out.png",
        "in.pxo",
    ]

    conn.close()


def test_m7_cli_help_completeness():
    # Verify main sfxg --help
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    commands = [
        "init",
        "doctor",
        "status",
        "add",
        "regen",
        "review",
        "approve",
        "reject",
        "import",
        "export",
        "batch",
        "edit",
        "serve",
        "fx",
    ]
    for cmd in commands:
        assert cmd in help_res.output, f"command {cmd} missing from sfxg --help"

    # Verify subcommands have working --help
    for cmd in ["add", "fx", "import", "export", "batch", "edit", "serve"]:
        sub_help = runner.invoke(app, [cmd, "--help"])
        assert sub_help.exit_code == 0
