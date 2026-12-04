"""`sfxg` command line. Subcommands are added per milestone; heavy imports stay local."""

from __future__ import annotations

import json
import os
from pathlib import Path

import typer

from . import config, db, doctor

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Local-first sprite, VFX and atlas pipeline.")
fx_app = typer.Typer(no_args_is_help=True, help="Author, render and check pixelfx effects.")
app.add_typer(fx_app, name="fx")


@app.callback()
def _root(workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Workspace dir (default ./project).")):
    if workspace is not None:
        os.environ[config.WORKSPACE_ENV] = str(workspace.expanduser().resolve())


def _ws() -> config.Workspace:
    return config.find_workspace()


@app.command()
def init(name: str = typer.Option("SpriteFXGen Game", help="Project name.")) -> None:
    """Create the workspace, palette and database."""
    ws = _ws()
    cfg = ws.ensure()
    if name != "SpriteFXGen Game":
        cfg["name"] = name
        ws.save(cfg)
    conn = db.init_db(ws.db_path)
    db.upsert_palette(conn, cfg["palette"]["id"], cfg["palette"]["id"], cfg["palette"]["colors"])
    conn.close()
    typer.echo(f"workspace ready: {ws.root}")
    typer.echo(f"  project.json, palette.hex ({len(cfg['palette']['colors'])} colours), sfxg.db")


@app.command(name="doctor")
def doctor_cmd(
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Check python, node, torch/CUDA, vendors and weights."""
    ws = _ws()
    checks = doctor.run(ws)
    if as_json:
        typer.echo(doctor.as_json(checks))
    else:
        for c in checks:
            typer.echo(c.line())
        if not doctor.all_green(checks):
            typer.echo("\nnot all green: fix the FAIL lines above.")
    raise typer.Exit(0 if doctor.all_green(checks) else 1)


@app.command()
def status() -> None:
    """List assets and their pipeline state."""
    ws = _ws()
    conn = db.init_db(ws.db_path)
    rows = db.list_assets(conn)
    if not rows:
        typer.echo("no assets yet")
        return
    for a in rows:
        typer.echo(f"{a.id:<28} {a.kind:<5} {a.status:<12} {a.w}x{a.h}  {a.name}")
    typer.echo(json.dumps({"assets": len(rows)}))
