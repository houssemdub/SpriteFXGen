"""M5 acceptance gate: local dashboard single-file UI, tabs, SSE live progress, settings persistence."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from spritefxgen import config
from spritefxgen.cli import app
from spritefxgen.server import HTML_PATH
from spritefxgen.server import app as fastapi_app

runner = CliRunner()
client = TestClient(fastapi_app)


def test_m5_single_file_dashboard_purity():
    # UI golden rule: single file, inline CSS/JS, zero CDN/external fonts
    assert HTML_PATH.is_file(), "web/index.html missing"
    html = HTML_PATH.read_text(encoding="utf-8")

    # Zero CDN / external fonts / external scripts
    assert "cdn.jsdelivr" not in html
    assert "cdnjs.cloudflare" not in html
    assert "fonts.googleapis.com" not in html
    assert '<link rel="stylesheet" href="http' not in html
    assert '<script src="http' not in html

    # Essential UI elements present
    assert 'data-theme="dark"' in html, "default dark theme missing"
    assert "theme-toggle" in html
    assert "tab-library" in html
    assert "tab-generate" in html
    assert "tab-review" in html
    assert "tab-atlases" in html
    assert "tab-settings" in html
    assert "/api/events" in html, "SSE connection missing"


def test_m5_dashboard_server_and_api(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    # Initialize workspace
    runner.invoke(app, ["init"])

    # 1. Dashboard root endpoint
    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "SpriteFXGen" in res_root.text

    res_index = client.get("/index.html")
    assert res_index.status_code == 200
    assert "SpriteFXGen" in res_index.text

    # 2. Settings API: read and write persisted to project.json
    res_get_settings = client.get("/api/settings")
    assert res_get_settings.status_code == 200
    cfg = res_get_settings.json()
    assert "name" in cfg and "palette" in cfg

    # Update settings
    cfg["name"] = "My Custom RPG"
    cfg["fps"] = 16
    res_post_settings = client.post("/api/settings", json=cfg)
    assert res_post_settings.status_code == 200

    # Verify persisted to project.json on disk
    ws = config.Workspace(ws_dir)
    disk_cfg = json.loads((ws.root / "project.json").read_text(encoding="utf-8"))
    assert disk_cfg["name"] == "My Custom RPG"
    assert disk_cfg["fps"] == 16

    # 3. Generation via REST API
    gen_payload = {
        "kind": "still",
        "prompt": "ruby amulet",
        "size": 32,
        "anchor": "feet",
        "seed": 42,
        "n": 2,
        "provider": "fake",
        "outline": False,
    }
    res_gen = client.post("/api/assets/generate", json=gen_payload)
    assert res_gen.status_code == 200
    data_gen = res_gen.json()
    assert data_gen["status"] == "ok"
    assert data_gen["asset_id"] == "ruby-amulet"

    # Verify asset is listed
    res_list = client.get("/api/assets")
    assert res_list.status_code == 200
    asset_ids = [a["id"] for a in res_list.json()]
    assert "ruby-amulet" in asset_ids

    # 4. SSE Events endpoint
    with client.stream("GET", "/api/events") as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            if line.startswith("data:"):
                event_data = json.loads(line.replace("data:", "").strip())
                assert event_data.get("type") == "connected"
                break
