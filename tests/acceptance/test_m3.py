"""M3 acceptance gate: contact sheets/GIFs presence, CLI & API review triage and human approval gate."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from spritefxgen import config, db
from spritefxgen.cli import app
from spritefxgen.server import app as fastapi_app

runner = CliRunner()
client = TestClient(fastapi_app)


def test_m3_review_and_approval_cli(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    runner.invoke(app, ["init"])
    runner.invoke(
        app,
        ["add", "blue mana crystal", "--kind", "still", "--size", "32", "--provider", "fake"],
    )

    asset_id = "blue-mana-crystal"
    ws = config.Workspace(ws_dir)
    asset_dir = ws.resolve("assets", asset_id)

    # 1. Contact sheets (1x/3x) + GIF auto-built for every asset
    assert (asset_dir / "contact_1x.png").is_file()
    assert (asset_dir / "contact_3x.png").is_file()
    assert (asset_dir / "preview.gif").is_file()

    # 2. sfxg review <id> works via CLI
    review_res = runner.invoke(app, ["review", asset_id, "--no-vlm"])
    assert review_res.exit_code == 0
    assert "review for blue-mana-crystal:" in review_res.output

    conn = db.init_db(ws.db_path)
    reviews = db.list_reviews(conn, asset_id)
    assert len(reviews) == 1
    assert reviews[0]["reviewer"] == "vlm"
    assert reviews[0]["verdict"] in ("pass", "fix", "reject")

    # VLM triage does NOT approve the asset (human approval is the final gate)
    asset = db.get_asset(conn, asset_id)
    assert asset is not None
    assert asset.status == "review"

    # 3. sfxg approve <id> works via CLI
    approve_res = runner.invoke(app, ["approve", asset_id, "--note", "looks sharp"])
    assert approve_res.exit_code == 0
    assert "approved asset: blue-mana-crystal [approved]" in approve_res.output

    asset_approved = db.get_asset(conn, asset_id)
    assert asset_approved.status == "approved"

    human_reviews = db.list_reviews(conn, asset_id)
    assert len(human_reviews) == 2
    assert human_reviews[1]["reviewer"] == "human"
    assert human_reviews[1]["verdict"] == "pass"
    conn.close()


def test_m3_review_and_approval_api(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    runner.invoke(app, ["init"])
    runner.invoke(
        app,
        ["add", "magic shield", "--kind", "still", "--size", "32", "--provider", "fake"],
    )
    asset_id = "magic-shield"

    # API review endpoint
    resp_review = client.post(f"/api/assets/{asset_id}/review?vlm=false")
    assert resp_review.status_code == 200
    data = resp_review.json()
    assert "verdict" in data and "score" in data

    # API get reviews
    resp_reviews = client.get(f"/api/assets/{asset_id}/reviews")
    assert resp_reviews.status_code == 200
    revs = resp_reviews.json()
    assert len(revs) == 1
    assert revs[0]["reviewer"] == "vlm"

    # API approve endpoint
    resp_approve = client.post(f"/api/assets/{asset_id}/approve", json={"note": "API approved"})
    assert resp_approve.status_code == 200
    assert resp_approve.json()["status"] == "approved"

    # Verify status changed
    resp_asset = client.get(f"/api/assets/{asset_id}")
    assert resp_asset.status_code == 200
    assert resp_asset.json()["status"] == "approved"

    # API reject test
    runner.invoke(
        app,
        ["add", "rusty dagger", "--kind", "still", "--size", "32", "--provider", "fake"],
    )
    dagger_id = "rusty-dagger"
    resp_reject = client.post(f"/api/assets/{dagger_id}/reject", json={"reason": "crooked blade"})
    assert resp_reject.status_code == 200
    assert resp_reject.json()["status"] == "rejected"

    resp_dagger = client.get(f"/api/assets/{dagger_id}")
    assert resp_dagger.json()["status"] == "rejected"
