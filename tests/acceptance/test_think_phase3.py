"""THINK.md Phase 3 tests: shared action canvas, fixed foot pivot, atlas pivot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from spritefxgen import config, db
from spritefxgen.cli import app
from spritefxgen.imaging.animator import ACTION_CANVAS_PIVOT, action_canvas_size

runner = CliRunner()


def _workspace(tmp_path: Path, monkeypatch) -> config.Workspace:
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))
    assert runner.invoke(app, ["init"]).exit_code == 0
    return config.Workspace(ws_dir)


def test_action_frames_use_shared_larger_canvas(tmp_path: Path, monkeypatch):
    ws = _workspace(tmp_path, monkeypatch)
    assert runner.invoke(app, ["add", "canvas fox", "--provider", "fake"]).exit_code == 0
    assert runner.invoke(app, ["animate", "canvas-fox", "--actions", "idle,jump,attack"]).exit_code == 0

    expected = action_canvas_size(64)
    assert expected == 96
    asset_dir = ws.resolve("assets", "canvas-fox")
    for act in ("idle", "jump", "attack"):
        frames = sorted((asset_dir / "actions" / act).glob("*.png"))
        assert frames
        for path in frames:
            assert Image.open(path).size == (expected, expected), path

    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, "canvas-fox")
    conn.close()
    assert asset is not None
    canvas = asset.meta["action_canvas"]
    assert canvas["w"] == canvas["h"] == expected
    assert tuple(canvas["pivot"]) == ACTION_CANVAS_PIVOT


def test_frames_stay_on_one_pivot_and_are_not_recentred(tmp_path: Path, monkeypatch):
    ws = _workspace(tmp_path, monkeypatch)
    assert runner.invoke(app, ["add", "pivot knight", "--provider", "fake"]).exit_code == 0
    assert runner.invoke(app, ["animate", "pivot-knight", "--actions", "jump"]).exit_code == 0

    asset_dir = ws.resolve("assets", "pivot-knight")
    frames = sorted((asset_dir / "actions" / "jump").glob("*.png"))
    lowest = []
    for path in frames:
        alpha = np.array(Image.open(path))[:, :, 3]
        rows = np.nonzero(alpha.any(axis=1))[0]
        lowest.append(int(rows.max()))
        assert rows.max() < alpha.shape[0] - 1, f"{path.name} was re-centred/trimmed to the edge"
    assert min(lowest) < max(lowest), "jump frames were vertically re-centred instead of using a fixed pivot"


def test_atlas_action_tags_use_action_canvas_pivot(tmp_path: Path, monkeypatch):
    ws = _workspace(tmp_path, monkeypatch)
    assert runner.invoke(app, ["add", "pivot rogue", "--provider", "fake"]).exit_code == 0
    assert runner.invoke(app, ["animate", "pivot-rogue", "--actions", "idle,attack"]).exit_code == 0
    assert runner.invoke(app, ["approve", "pivot-rogue"]).exit_code == 0
    assert runner.invoke(app, ["export", "--atlas", "phase3"]).exit_code == 0

    manifest = json.loads(ws.resolve("atlases", "phase3.json").read_text(encoding="utf-8"))
    tags = {t["name"]: t for t in manifest["meta"]["frameTags"]}
    action_frames = [f for f in manifest["frames"].values() if f["sourceSize"]["w"] == 96]
    assert action_frames
    for frame in action_frames:
        assert frame["pivot"] == {"x": ACTION_CANVAS_PIVOT[0], "y": ACTION_CANVAS_PIVOT[1]}

    still = manifest["frames"]["pivot-rogue"]
    assert still["pivot"] == {"x": 0.5, "y": 1.0}
    assert "pivot-rogue-idle" in tags and tags["pivot-rogue-idle"]["loop"] is True
