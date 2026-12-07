"""Tests for procedural pixel-art animation engine, action states, and multi-tag atlas export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from spritefxgen import config, db
from spritefxgen.cli import app
from spritefxgen.imaging.animator import (
    ACTION_SPECS,
    ALL_ACTIONS,
    action_frame_durations,
    analyze_sprite,
    animate_attack,
    animate_death,
    animate_hurt,
    animate_idle,
    animate_walk,
    generate_action_suite,
    infer_archetype_hint,
)
from spritefxgen.imaging.palette import parse_palette
from spritefxgen.imaging.quality import pick_best_variant, score_sprite
from spritefxgen.server import app as fastapi_app

runner = CliRunner()
client = TestClient(fastapi_app)


def make_test_character_sprite() -> Image.Image:
    """Create a 32x32 humanoid pixel art test sprite with head, torso, arms, legs."""
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    # Head (rows 6 to 11, cols 13 to 18)
    arr[6:12, 13:19] = [230, 180, 140, 255]
    # Torso (rows 12 to 20, cols 11 to 20)
    arr[12:21, 11:21] = [50, 90, 180, 255]
    # Legs (rows 21 to 29, cols 12 to 19)
    arr[21:30, 12:15] = [40, 40, 60, 255]
    arr[21:30, 16:19] = [40, 40, 60, 255]
    # Weapon in right hand (rows 10 to 22, cols 22 to 24)
    arr[10:23, 22:25] = [200, 200, 210, 255]
    return Image.fromarray(arr, mode="RGBA")


def test_procedural_animator_modes():
    base = make_test_character_sprite()

    # 1. Idle animation
    idle_frames = animate_idle(base, num_frames=6, bob_px=1)
    assert len(idle_frames) == 6
    for f in idle_frames:
        assert f.size == (32, 32)
        assert f.getbbox() is not None

    # 2. Walk cycle
    walk_frames = animate_walk(base, num_frames=8, stride_px=2)
    assert len(walk_frames) == 8
    for f in walk_frames:
        assert f.size == (32, 32)

    # 3. Attack strike
    attack_frames = animate_attack(base, num_frames=6)
    assert len(attack_frames) == 6
    # Impact frame (frame 3) should have forward lunge / slash particles
    f_impact = np.array(attack_frames[3])
    assert np.any(f_impact[:, :, 3] > 0)

    # 4. Hurt recoil
    hurt_frames = animate_hurt(base, num_frames=4)
    assert len(hurt_frames) == 4
    # Frame 0 should have white hit flash
    f_flash = np.array(hurt_frames[0])
    opaque_pixels = f_flash[f_flash[:, :, 3] > 0]
    assert np.all(opaque_pixels[:, :3] == 250)

    # 5. Death collapse
    death_frames = animate_death(base, num_frames=7)
    assert len(death_frames) == 7
    # Final frame should have flat collapsed height
    final_bbox = death_frames[-1].getbbox()
    assert final_bbox is not None
    assert (final_bbox[3] - final_bbox[1]) < (base.getbbox()[3] - base.getbbox()[1])

    # 6. Complete suite generator: every action, every recommended frame count
    suite = generate_action_suite(base)
    assert set(suite.keys()) == set(ALL_ACTIONS)
    for act, frames in suite.items():
        assert len(frames) == ACTION_SPECS[act].frames, act
        assert all(f.size == (32, 32) for f in frames), act
        assert all(f.getbbox() is not None for f in frames), act

    # 7. Determinism: same sprite + palette => identical pixels
    first = generate_action_suite(base, actions=["idle", "walk", "run", "jump"])
    second = generate_action_suite(base, actions=["idle", "walk", "run", "jump"])
    for act in first:
        assert [f.tobytes() for f in first[act]] == [f.tobytes() for f in second[act]], act


def test_palette_lock_and_timing():
    base = make_test_character_sprite()
    palette = ["#172038", "#4f8fba", "#e7d5b3", "#a53030"]
    expected = {tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) for c in palette}

    for act in ("idle", "walk", "attack", "death"):
        frames = generate_action_suite(base, actions=[act], palette_colors=parse_palette(palette))[act]
        for frame in frames:
            arr = np.array(frame)
            opaque = arr[arr[:, :, 3] > 0][:, :3]
            assert {tuple(int(v) for v in rgb) for rgb in opaque} <= expected, act

    # Timing is tuned per action, with per-frame durations for one-shots.
    assert len(action_frame_durations("attack")) == ACTION_SPECS["attack"].frames
    assert len(action_frame_durations("jump")) == ACTION_SPECS["jump"].frames
    assert abs(sum(action_frame_durations("hurt")) - 5 * 1000 / 14) <= 5
    assert ACTION_SPECS["walk"].loop is True
    assert ACTION_SPECS["jump"].loop is False


def make_winged_sprite() -> Image.Image:
    """Wide bat-like silhouette with balanced lateral wing masses."""
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    arr[8:26, 14:19] = [60, 45, 80, 255]  # body
    for y in range(4, 28):
        span = min(14, 4 + abs(y - 16))
        arr[y, max(0, 14 - span) : 14] = [40, 30, 60, 255]
        arr[y, 19 : min(32, 19 + span)] = [40, 30, 60, 255]
    arr[24:30, 13:15] = [40, 30, 60, 255]
    arr[24:30, 18:20] = [40, 30, 60, 255]
    return Image.fromarray(arr, mode="RGBA")


def test_rig_inference_and_quality():
    humanoid = make_test_character_sprite()
    winged = make_winged_sprite()
    assert analyze_sprite(humanoid).archetype == "humanoid"
    assert analyze_sprite(winged).archetype == "winged"

    # Prompt metadata can override an ambiguous silhouette.
    assert infer_archetype_hint("ember fox spirit") == "quadruped"
    assert infer_archetype_hint("storm harpy with azure wings") == "winged"
    assert infer_archetype_hint("moss slime") == "blob"
    assert infer_archetype_hint("arcane knight") == "humanoid"

    empty = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    assert score_sprite(empty)["score"] == 0.0
    assert pick_best_variant([empty, humanoid]) == 1
    assert score_sprite(humanoid)["score"] > 50


def test_animate_asset_pipeline_and_cli(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    runner.invoke(app, ["init"])
    runner.invoke(
        app,
        ["add", "crystal knight", "--kind", "still", "--size", "32", "--provider", "fake"],
    )

    asset_id = "crystal-knight"
    ws = config.Workspace(ws_dir)
    asset_dir = ws.resolve("assets", asset_id)

    # Test CLI animate command
    anim_res = runner.invoke(app, ["animate", asset_id, "--actions", "all"])
    assert anim_res.exit_code == 0
    assert "synthesized animations for crystal-knight:" in anim_res.output
    assert "idle" in anim_res.output
    assert "attack" in anim_res.output
    assert "jump" in anim_res.output

    # Check generated files on disk for the full action suite
    for act in ALL_ACTIONS:
        assert (asset_dir / f"anim_{act}.gif").is_file(), f"missing anim_{act}.gif"
        assert (asset_dir / f"anim_{act}_sheet_1x.png").is_file(), f"missing {act} 1x sheet"
        assert (asset_dir / f"anim_{act}_sheet_3x.png").is_file(), f"missing {act} 3x sheet"
        act_folder = asset_dir / "actions" / act
        assert act_folder.is_dir()
        assert len(list(act_folder.glob("*.png"))) == ACTION_SPECS[act].frames

    # Metadata records tuned timing, loop flags and the auto-selected variant.
    conn = db.init_db(ws.db_path)
    stored = db.get_asset(conn, asset_id)
    conn.close()
    assert stored is not None
    meta = stored.meta
    assert 0 <= int(meta["selected_variant"]) < 4
    assert meta["actions"]["walk"]["loop"] is True
    assert meta["actions"]["jump"]["loop"] is False
    assert meta["actions"]["attack"]["fps"] == ACTION_SPECS["attack"].fps
    assert len(meta["actions"]["attack"]["frame_durations_ms"]) == ACTION_SPECS["attack"].frames
    assert meta["archetype"] in {"humanoid", "winged", "quadruped", "blob"}

    # Approve and export to atlas
    runner.invoke(app, ["approve", asset_id])
    export_res = runner.invoke(app, ["export", "--atlas", "action_game", "--extrude"])
    assert export_res.exit_code == 0

    # Verify Aseprite JSON contains action animation tags
    json_path = ws.resolve("atlases", "action_game.json")
    manifest = json.loads(json_path.read_text(encoding="utf-8"))
    tag_names = {t["name"] for t in manifest["meta"]["frameTags"]}

    assert "crystal-knight" in tag_names
    for act in ALL_ACTIONS:
        assert f"crystal-knight-{act}" in tag_names, act
    # Per-frame durations survive the atlas export.
    durations = {f["duration"] for f in manifest["frames"].values() if f["duration"] != 100}
    assert durations, "expected tuned frame durations in atlas"


def test_animate_api_endpoint(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    runner.invoke(app, ["init"])
    runner.invoke(
        app,
        ["add", "shadow rogue", "--kind", "still", "--size", "32", "--provider", "fake"],
    )

    catalogue = client.get("/api/actions")
    assert catalogue.status_code == 200
    assert {item["name"] for item in catalogue.json()} == set(ALL_ACTIONS)

    # Call API animate endpoint
    resp = client.post(
        "/api/assets/shadow-rogue/animate",
        json={"actions": ["idle", "attack", "death"], "fps": 12},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "idle" in data["actions"]
    assert "attack" in data["actions"]
    assert "death" in data["actions"]
