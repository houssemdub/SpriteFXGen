"""M0 acceptance gate: scaffold, init, doctor, DB, CLI."""

from __future__ import annotations

import json
import sqlite3
import tomllib
from pathlib import Path

from typer.testing import CliRunner

from spritefxgen import config, doctor
from spritefxgen.cli import app

runner = CliRunner()


def test_pyproject_entrypoint():
    repo_root = Path(__file__).resolve().parent.parent.parent
    pyproject_path = repo_root / "pyproject.toml"
    assert pyproject_path.is_file(), "pyproject.toml missing"

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    scripts = data.get("project", {}).get("scripts", {})
    assert "sfxg" in scripts, "sfxg entrypoint missing from pyproject.toml"
    assert scripts["sfxg"] == "spritefxgen.cli:app"


def test_init_creates_workspace_and_db(tmp_path: Path, monkeypatch):
    ws_dir = tmp_path / "project"
    monkeypatch.setenv(config.WORKSPACE_ENV, str(ws_dir))

    result = runner.invoke(app, ["init", "--name", "Test Game"])
    assert result.exit_code == 0
    assert "workspace ready" in result.output

    ws = config.Workspace(ws_dir)
    assert ws.project_json.is_file()
    assert ws.palette_hex.is_file()
    assert ws.db_path.is_file()

    cfg = ws.load()
    assert cfg["name"] == "Test Game"
    assert len(cfg["palette"]["colors"]) == 32

    # Check database and tables
    conn = sqlite3.connect(str(ws.db_path))
    user_version = conn.execute("PRAGMA user_version").fetchone()[0]
    assert user_version == 1

    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"assets", "jobs", "palettes", "reviews", "atlases"}.issubset(tables)

    # Check palette was upserted
    palettes = conn.execute("SELECT id, name, colors_json FROM palettes").fetchall()
    assert len(palettes) == 1
    assert palettes[0][0] == "master"
    assert len(json.loads(palettes[0][2])) == 32
    conn.close()


def test_doctor_runs_and_reports_green(monkeypatch):
    ws = config.find_workspace()
    checks = doctor.run(ws)
    assert len(checks) >= 6
    assert doctor.all_green(checks), f"doctor reported failures: {[c for c in checks if not c.ok and c.required]}"

    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, list)
    names = {c["name"] for c in data}
    assert {"python", "node", "torch", "cuda", "vendor rdflow", "vendor pixelfx", "weights"}.issubset(names)


def test_path_traversal_guard(tmp_path: Path):
    ws = config.Workspace(tmp_path / "project")
    ws.ensure()

    # inside workspace is fine
    assert ws.resolve("assets", "foo.png") == (tmp_path / "project" / "assets" / "foo.png").resolve()

    # outside must raise ConfigError
    import pytest

    with pytest.raises(config.ConfigError, match="escapes workspace"):
        ws.resolve("..", "escape.txt")
