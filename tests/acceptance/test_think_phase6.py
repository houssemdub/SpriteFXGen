"""THINK.md Phase 6 tests: video backend wiring, replay regen, fallback, timing/events."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from spritefxgen import config, db, pipeline
from spritefxgen.cli import app
from spritefxgen.imaging.animator import ACTION_SPECS, action_timing_durations, animation_events
from spritefxgen.server import app as fastapi_app

runner = CliRunner()
client = TestClient(fastapi_app)


def _workspace(tmp_path: Path, monkeypatch) -> config.Workspace:
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))
    assert runner.invoke(app, ["init"]).exit_code == 0
    return config.Workspace(ws_dir)


def _fake_video_config(ws: config.Workspace) -> None:
    """The fake provider is not a real Wan re-render, so disable the fidelity gate."""
    cfg = ws.load()
    video = cfg.setdefault("animation", {}).setdefault("video", {})
    video["min_base_similarity"] = 0.0
    ws.save(cfg)


def _hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*.png"))
    }


def test_video_backend_writes_clips_metadata_and_frames(tmp_path: Path, monkeypatch):
    ws = _workspace(tmp_path, monkeypatch)
    _fake_video_config(ws)
    assert runner.invoke(app, ["add", "wan fox", "--provider", "fake"]).exit_code == 0

    asset = pipeline.animate_asset(
        ws,
        "wan-fox",
        actions=["idle", "walk", "attack"],
        backend="video",
        video_provider="fake",
    )
    meta = asset.meta
    assert meta["animation_backend"] == "video"
    assert set(meta["raw_clips"]) == {"idle", "walk"}
    assert meta["actions"]["attack"]["backend"] == "procedural"

    asset_dir = ws.resolve("assets", "wan-fox")
    for act in ("idle", "walk"):
        info = meta["actions"][act]
        assert info["backend"] == "video"
        assert info["timing"] == "video"
        assert info["key_poses"]
        assert info["raw_clip"]["hash"] == meta["raw_clips"][act]["hash"]
        assert (asset_dir / info["raw_clip"]["dir"] / "clip.json").is_file()
        frames = sorted((asset_dir / "actions" / act).glob("*.png"))
        assert len(frames) == info["frames"]
        assert Image.open(frames[0]).size == (96, 96)
        for event in info["events"]:
            assert 0 <= event["frame"] < info["frames"]
    assert (asset_dir / "preview.gif").is_file()


def test_regen_replays_raw_clips_byte_identically(tmp_path: Path, monkeypatch):
    ws = _workspace(tmp_path, monkeypatch)
    _fake_video_config(ws)
    assert runner.invoke(app, ["add", "replay fox", "--provider", "fake"]).exit_code == 0
    pipeline.animate_asset(ws, "replay-fox", actions=["walk"], backend="video", video_provider="fake")

    asset_dir = ws.resolve("assets", "replay-fox")
    before_actions = _hashes(asset_dir / "actions")
    before_raw = _hashes(asset_dir / "raw")

    assert runner.invoke(app, ["regen", "replay-fox"]).exit_code == 0

    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, "replay-fox")
    conn.close()
    assert asset is not None
    assert asset.meta["actions"]["walk"]["backend"] == "video"
    assert asset.meta["animation_backend"] == "video"
    assert _hashes(asset_dir / "actions") == before_actions
    assert _hashes(asset_dir / "raw") == before_raw


def test_video_failure_falls_back_to_procedural(tmp_path: Path, monkeypatch):
    ws = _workspace(tmp_path, monkeypatch)
    assert runner.invoke(app, ["add", "fallback fox", "--provider", "fake"]).exit_code == 0

    class BrokenProvider:
        name = "broken"

        def generate_clip(self, *_args, **_kwargs):
            raise RuntimeError("simulated Wan failure")

        def metadata(self):
            return {"provider": "broken"}

        def unload(self):
            return None

    monkeypatch.setattr(pipeline, "get_video_provider", lambda _name, _ws: BrokenProvider())
    asset = pipeline.animate_asset(ws, "fallback-fox", actions=["walk"], backend="video", video_provider="broken")
    assert asset.meta["actions"]["walk"]["backend"] == "procedural-fallback"
    assert asset.meta["animation_backend"] == "procedural-fallback"
    assert (ws.resolve("assets", "fallback-fox", "actions", "walk", "00.png")).is_file()


def test_api_accepts_video_backend(tmp_path: Path, monkeypatch):
    ws = _workspace(tmp_path, monkeypatch)
    _fake_video_config(ws)
    assert runner.invoke(app, ["add", "api fox", "--provider", "fake"]).exit_code == 0
    resp = client.post(
        "/api/assets/api-fox/animate",
        json={"actions": ["walk"], "backend": "video", "video_provider": "fake"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["actions"]["walk"]["backend"] == "video"


def test_timing_and_events_scale_to_video_frame_counts():
    durations = action_timing_durations("attack", 5)
    assert len(durations) == 5
    assert abs(sum(durations) - 5 * 1000 / ACTION_SPECS["attack"].fps) <= 5
    events = animation_events("attack", 5)
    assert events == [{"frame": round(4 * 4 / 7), "name": "hit"}]
    walk_events = animation_events("walk", 16)
    assert [event["name"] for event in walk_events] == ["footstep", "footstep"]
    assert all(0 <= event["frame"] < 16 for event in walk_events)


def test_action_metadata_provides_atlas_loop_and_events(tmp_path: Path, monkeypatch):
    ws = _workspace(tmp_path, monkeypatch)
    _fake_video_config(ws)
    assert runner.invoke(app, ["add", "atlas fox", "--provider", "fake"]).exit_code == 0
    pipeline.animate_asset(ws, "atlas-fox", actions=["walk", "attack"], backend="video", video_provider="fake")
    assert runner.invoke(app, ["approve", "atlas-fox"]).exit_code == 0
    assert runner.invoke(app, ["export", "--atlas", "phase6"]).exit_code == 0

    manifest = json.loads(ws.resolve("atlases", "phase6.json").read_text(encoding="utf-8"))
    tags = {tag["name"]: tag for tag in manifest["meta"]["frameTags"]}
    assert tags["atlas-fox-walk"]["loop"] is True
    assert tags["atlas-fox-attack"]["loop"] is False
    assert [event["name"] for event in tags["atlas-fox-attack"]["events"]] == ["hit"]
