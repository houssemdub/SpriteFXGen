"""THINK.md Phase 2 tests: 64px character default, side-view captions, side-aware scoring, top-3 picks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from spritefxgen import config, db, pipeline
from spritefxgen.cli import app
from spritefxgen.imaging.quality import rank_variants, score_sprite
from spritefxgen.providers.captions import generate_offline_caption
from spritefxgen.server import app as fastapi_app

runner = CliRunner()
client = TestClient(fastapi_app)


def _workspace(tmp_path: Path, monkeypatch) -> config.Workspace:
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))
    assert runner.invoke(app, ["init"]).exit_code == 0
    return config.Workspace(ws_dir)


def _quadruped(legs: int = 4) -> Image.Image:
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[18:44, 8:56] = [150, 90, 50, 255]
    arr[14:28, 4:16] = [170, 110, 60, 255]
    xs = [10, 22, 38, 50] if legs == 4 else []
    if legs == 4:
        for x in xs:
            arr[44:64, x : x + 5] = [90, 60, 40, 255]
    else:
        arr[44:64, 12:52] = [90, 60, 40, 255]  # fused mass, no separated legs
    return Image.fromarray(arr, mode="RGBA")


def test_default_character_size_is_64(tmp_path: Path, monkeypatch):
    ws = _workspace(tmp_path, monkeypatch)
    result = runner.invoke(app, ["add", "side knight", "--provider", "fake"])
    assert result.exit_code == 0, result.output

    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, "side-knight")
    conn.close()
    assert asset is not None
    assert (asset.w, asset.h) == (64, 64)
    assert Image.open(ws.resolve("assets", "side-knight", "00.png")).size == (64, 64)


def test_captions_request_side_view_and_separated_limbs():
    palette = ["#172038", "#4f8fba", "#e7d5b3", "#a53030"]
    for prompt in ("ember fox spirit", "arcane knight", "storm harpy"):
        caption = generate_offline_caption(prompt, palette, seed=7).lower()
        assert "side" in caption, prompt
        assert "right" in caption, prompt
        assert "separated" in caption or "clear gap" in caption, prompt
    # Blobs are intentionally front-facing; side-view language should not be forced.
    slime = generate_offline_caption("moss slime", palette, seed=7).lower()
    assert "facing directly forward" in slime


def test_side_view_scoring_rewards_separated_legs():
    separated = _quadruped(legs=4)
    fused = _quadruped(legs=0)
    separated_score = score_sprite(separated, archetype="quadruped")
    fused_score = score_sprite(fused, archetype="quadruped")

    assert separated_score["limb"] == 1.0
    assert fused_score["limb"] < 1.0
    assert separated_score["score"] > fused_score["score"]
    # Symmetry is dropped for side views: mirroring cannot change the score.
    assert (
        score_sprite(separated.transpose(Image.Transpose.FLIP_LEFT_RIGHT), "quadruped")["score"]
        == (separated_score["score"])
    )
    ranking = rank_variants([fused, separated], archetype="quadruped", top=2)
    assert ranking[0] == 1


def test_top_three_candidates_are_stored_and_selectable(tmp_path: Path, monkeypatch):
    ws = _workspace(tmp_path, monkeypatch)
    assert runner.invoke(app, ["add", "top fox", "--provider", "fake"]).exit_code == 0

    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, "top-fox")
    conn.close()
    assert asset is not None
    meta = asset.meta
    ranking = meta["candidate_ranking"]
    assert len(ranking) == 3
    assert len(set(ranking)) == 3
    assert meta["selected_variant"] == ranking[0]
    assert [c["variant"] for c in meta["candidates"]] == ranking

    target = ranking[2]
    updated = pipeline.select_variant(ws, "top-fox", target)
    assert updated.meta["selected_variant"] == target
    assert updated.meta["selection_source"] == "human"

    resp = client.post("/api/assets/top-fox/select-variant", json={"variant": ranking[1]})
    assert resp.status_code == 200
    assert resp.json()["selected_variant"] == ranking[1]
    conn = db.init_db(ws.db_path)
    final = db.get_asset(conn, "top-fox")
    conn.close()
    assert final is not None and final.meta["selected_variant"] == ranking[1]
