"""THINK.md Phase 1 regression tests: confirmed animator, normalize, regen, VLM and atlas defects.

Each test is written against the observable defect, not an implementation detail, so
it keeps passing if the fix is refactored.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from typer.testing import CliRunner

from spritefxgen import config, db
from spritefxgen.cli import app
from spritefxgen.imaging import animator
from spritefxgen.imaging.animator import (
    ACTION_SPECS,
    ALL_ACTIONS,
    generate_action_suite,
    unique_frame_count,
)
from spritefxgen.imaging.normalize import normalize_sprite
from spritefxgen.imaging.packer import FrameInput, pack_atlas
from spritefxgen.imaging.palette import parse_palette
from spritefxgen.review import vlm

runner = CliRunner()

BRIGHT = (231, 213, 179)  # #e7d5b3
DARK = (23, 32, 56)  # #172038
TEST_PALETTE = ["#172038", "#4f8fba", "#e7d5b3", "#a53030"]


def make_grounded_humanoid(bright_legs: bool = False) -> Image.Image:
    """32x32 humanoid whose feet touch the bottom row, like a feet-anchored still."""
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    arr[4:10, 13:19] = [230, 180, 140, 255]  # head
    arr[10:20, 11:21] = [50, 90, 180, 255]  # torso
    leg = [*BRIGHT, 255] if bright_legs else [40, 40, 60, 255]
    arr[20:32, 12:15] = leg
    arr[20:32, 16:19] = leg
    return Image.fromarray(arr, mode="RGBA")


def luminance(rgb: tuple[int, int, int]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _init_workspace(tmp_path: Path, monkeypatch) -> config.Workspace:
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))
    assert runner.invoke(app, ["init"]).exit_code == 0
    return config.Workspace(ws_dir)


# ---------------------------------------------------------------------------
# 1. Jump leaves the ground; out-of-range warp samples are transparent
# ---------------------------------------------------------------------------


def test_warp_out_of_range_is_transparent():
    arr = np.full((4, 4, 4), 255, dtype=np.uint8)
    dx = np.full((4, 4), 10.0)
    dy = np.zeros((4, 4))
    out = animator._warp(arr, dx, dy)
    assert not out[:, :, 3].any(), "out-of-range samples must not smear edge pixels"


def test_jump_apex_clears_the_ground():
    base = make_grounded_humanoid()
    assert np.array(base)[-1, :, 3].any(), "fixture must touch the bottom row"

    frames = generate_action_suite(base, actions=["jump"])["jump"]
    alpha = [np.array(f)[:, :, 3] for f in frames]
    lowest = [int(np.nonzero(a.any(axis=1))[0].max()) for a in alpha]
    apex = int(np.argmin(lowest))

    assert lowest[apex] < 31, f"apex frame never leaves the ground: {lowest}"
    assert not alpha[apex][-1].any(), "apex frame should have an empty bottom row"
    assert lowest[0] == 31 and lowest[-1] == 31, "jump must start and end grounded"


# ---------------------------------------------------------------------------
# 2. Slash edge uses the darkest palette colour
# ---------------------------------------------------------------------------


def test_slash_edge_uses_darkest_palette_colour():
    colours = animator._palette_colors(TEST_PALETTE)
    lums = [luminance(c) for c in colours]
    assert lums[0] == max(lums), "primary slash colour should be the brightest"
    assert lums[3] == min(lums), f"slash edge should use the darkest colour, got {colours[3]}"


# ---------------------------------------------------------------------------
# 3. Quadruped locomotion is not the biped motion on a different silhouette
# ---------------------------------------------------------------------------


def test_quadruped_walk_uses_its_own_gait():
    base = make_grounded_humanoid()
    biped = generate_action_suite(base, actions=["walk"], archetype_hint="humanoid")["walk"]
    quadruped = generate_action_suite(base, actions=["walk"], archetype_hint="quadruped")["walk"]

    assert [f.tobytes() for f in quadruped] != [f.tobytes() for f in biped]
    assert unique_frame_count(quadruped) >= 5, "quadruped walk must have real motion"


def make_wide_quadruped() -> Image.Image:
    """Side-view 64x64 quadruped with four separated leg columns."""
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[20:46, 10:54] = [150, 90, 50, 255]  # body
    arr[16:30, 6:18] = [170, 110, 60, 255]  # head
    for x in (14, 24, 38, 48):
        arr[46:64, x : x + 6] = [90, 60, 40, 255]
    return Image.fromarray(arr, mode="RGBA")


def test_quadruped_legs_step_on_separate_beats():
    base = make_wide_quadruped()
    rig = animator.analyze_sprite(base, archetype_hint="quadruped")
    columns = animator.detect_leg_columns(rig)
    assert len(columns) == 4, f"expected four leg columns, detected {columns}"

    ys, xs = np.mgrid[0:64, 0:64].astype(float)
    ny = np.clip((ys - rig.top) / rig.height_px, 0.0, 1.0)
    dx, _dy = animator._quadruped_loop(rig, "walk", ys, xs, ny, math.pi / 8, {"stride": 2.0})
    leg_dx = [round(float(dx[63, int(centre)]), 3) for centre in columns]
    assert len(set(leg_dx)) == 4, f"legs do not have four distinct phases: {leg_dx}"


# ---------------------------------------------------------------------------
# 5. Unique-frame check: no looping action may be static
# ---------------------------------------------------------------------------


def test_loop_actions_have_real_motion():
    base = make_grounded_humanoid()
    counts = {
        act: unique_frame_count(generate_action_suite(base, actions=[act])[act])
        for act in ("idle", "afk", "walk", "run", "crouch")
    }
    for act, count in counts.items():
        assert count >= 2, f"{act} is a static loop ({count} unique frames)"
    assert counts["walk"] >= 5, f"walk has only {counts['walk']} unique frames"
    assert counts["run"] >= 5, f"run has only {counts['run']} unique frames"


# ---------------------------------------------------------------------------
# 4. regen preserves the action suite and stays byte-identical
# ---------------------------------------------------------------------------


def test_regen_preserves_actions_and_is_byte_identical(tmp_path: Path, monkeypatch):
    ws = _init_workspace(tmp_path, monkeypatch)
    assert runner.invoke(app, ["add", "grounded knight", "--size", "32", "--provider", "fake"]).exit_code == 0
    anim = runner.invoke(app, ["animate", "grounded-knight", "--actions", "all", "--fps", "12"])
    assert anim.exit_code == 0, anim.output

    asset_dir = ws.resolve("assets", "grounded-knight")
    conn = db.init_db(ws.db_path)
    before = db.get_asset(conn, "grounded-knight")
    conn.close()
    assert before is not None
    meta_before = before.meta
    actions_before = set(meta_before["actions"])
    assert actions_before == set(ALL_ACTIONS)
    assert meta_before["animation_fps"] == 12
    assert {"frame": 4, "name": "hit"} in meta_before["actions"]["attack"]["events"]

    hashes_before = {
        p.relative_to(asset_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (asset_dir / "actions").rglob("*.png")
    }

    regen = runner.invoke(app, ["regen", "grounded-knight"])
    assert regen.exit_code == 0, regen.output

    conn = db.init_db(ws.db_path)
    after = db.get_asset(conn, "grounded-knight")
    conn.close()
    assert after is not None
    meta_after = after.meta
    assert set(meta_after.get("actions", {})) == actions_before, "regen dropped the action list"
    assert meta_after.get("animation_fps") == 12, "regen dropped the animation fps override"
    assert meta_after["actions"]["walk"]["fps"] == 12
    assert meta_after["actions"]["walk"]["loop"] is True
    assert meta_after["actions"]["attack"]["loop"] is False

    hashes_after = {
        p.relative_to(asset_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (asset_dir / "actions").rglob("*.png")
    }
    assert hashes_after == hashes_before, "regen re-rendered different animation frames"

    # 10. Loop/one-shot flags and frame events survive into the atlas manifest.
    assert runner.invoke(app, ["approve", "grounded-knight"]).exit_code == 0
    assert runner.invoke(app, ["export", "--atlas", "phase1"]).exit_code == 0
    manifest = json.loads(ws.resolve("atlases", "phase1.json").read_text(encoding="utf-8"))
    tags = {t["name"]: t for t in manifest["meta"]["frameTags"]}
    assert tags["grounded-knight-walk"]["loop"] is True
    assert tags["grounded-knight-attack"]["loop"] is False
    walk_events = tags["grounded-knight-walk"].get("events", [])
    assert {"frame": 0, "name": "footstep"} in walk_events
    assert [e["name"] for e in tags["grounded-knight-attack"].get("events", [])] == ["hit"]


# ---------------------------------------------------------------------------
# 6. Feet anchor leaves room for the bottom outline
# ---------------------------------------------------------------------------


def test_feet_anchor_can_draw_bottom_outline():
    base = make_grounded_humanoid(bright_legs=True)
    out = normalize_sprite(
        base,
        32,
        32,
        palette_colors=parse_palette(TEST_PALETTE),
        anchor="feet",
        outline=True,
    )
    arr = np.array(out)
    bottom_opaque = arr[-1][arr[-1][:, 3] > 0][:, :3]
    assert len(bottom_opaque) > 0
    assert np.all(bottom_opaque == DARK), f"bottom row is not outline: {np.unique(bottom_opaque, axis=0)}"

    leg_row = arr[-2]
    assert np.any(np.all(leg_row[:, :3] == BRIGHT, axis=1) & (leg_row[:, 3] > 0)), (
        "sprite content was clipped instead of moved up one pixel"
    )


# ---------------------------------------------------------------------------
# 7-9. VLM: action frames, keep_alive, longer timeout, visible errors
# ---------------------------------------------------------------------------


class _FakeResponse:
    status_code = 200

    def json(self) -> dict:
        return {"message": {"content": json.dumps({"verdict": "pass", "score": 95, "issues": []})}}


def test_vlm_sends_action_filmstrips_and_animation_rubric(tmp_path: Path, monkeypatch):
    ws = _init_workspace(tmp_path, monkeypatch)
    assert runner.invoke(app, ["add", "review knight", "--size", "32", "--provider", "fake"]).exit_code == 0
    assert runner.invoke(app, ["animate", "review-knight", "--actions", "idle,walk,attack"]).exit_code == 0

    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, "review-knight")
    conn.close()
    assert asset is not None

    captured: dict = {}

    def fake_post(url: str, json: dict, timeout: float):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr(vlm.httpx, "post", fake_post)
    report = vlm.triage_asset(ws, asset, use_ollama=True)
    assert report["verdict"] == "pass"

    payload = captured["json"]
    assert payload["keep_alive"] == 0, "Ollama must unload after triage so RD Flow can load"
    images = payload["messages"][1]["images"]
    assert len(images) > 2, "action filmstrips were not sent alongside the still contact sheets"

    prompt = json.dumps(payload["messages"]).lower()
    assert "foot sliding" in prompt
    assert "loop seam" in prompt


def test_vlm_timeout_is_long_and_errors_are_logged(tmp_path: Path, monkeypatch, caplog):
    ws = config.Workspace(tmp_path / "project")
    ws.ensure()
    asset_dir = ws.resolve("assets", "lonely-sprite")
    asset_dir.mkdir(parents=True)
    blank = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    for name in ("contact_1x.png", "contact_3x.png", "preview.gif"):
        blank.save(asset_dir / name)
    asset = db.Asset(
        id="lonely-sprite",
        kind="still",
        name="lonely sprite",
        status="review",
        w=32,
        h=32,
        anchor="feet",
        palette_id="master",
        provider="fake",
        meta_json="{}",
        path="assets/lonely-sprite",
    )

    def boom(*_args, **_kwargs):
        raise httpx.ConnectError("ollama is down")

    monkeypatch.setattr(vlm.httpx, "post", boom)
    with caplog.at_level(logging.WARNING, logger="spritefxgen.review.vlm"):
        report = vlm.triage_asset(ws, asset, use_ollama=True)

    assert report["verdict"] == "pass"
    assert any("Ollama" in record.message for record in caplog.records), "silent VLM fallback"
    default_timeout = inspect.signature(vlm.triage_asset).parameters["timeout"].default
    assert default_timeout >= 60, "cold Ollama model loads exceed the old 10s timeout"


# ---------------------------------------------------------------------------
# 10. Packer carries loop/one-shot flags and frame events on tags
# ---------------------------------------------------------------------------


def test_packer_carries_loop_flag_and_frame_events():
    image = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
    frames = [
        FrameInput(
            id="hero-walk 0",
            image=image,
            tag="hero-walk",
            loop=True,
            events=("footstep",),
        ),
        FrameInput(id="hero-walk 1", image=image, tag="hero-walk", loop=True),
        FrameInput(id="hero-attack 0", image=image, tag="hero-attack", loop=False),
        FrameInput(id="hero-attack 1", image=image, tag="hero-attack", loop=False, events=("hit",)),
    ]
    _atlas, data = pack_atlas(frames, padding=1)
    tags = {t["name"]: t for t in data["meta"]["frameTags"]}

    assert tags["hero-walk"]["loop"] is True
    assert tags["hero-walk"]["events"] == [{"frame": 0, "name": "footstep"}]
    assert tags["hero-attack"]["loop"] is False
    assert tags["hero-attack"]["events"] == [{"frame": 1, "name": "hit"}]


def test_action_specs_have_events_in_range():
    for act in ALL_ACTIONS:
        for frame, name in animator.action_events(act):
            assert name
            assert 0 <= frame < ACTION_SPECS[act].frames, f"{act} event frame {frame} out of range"
