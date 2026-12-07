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


@fx_app.command(name="list")
def fx_list(
    pattern: str = typer.Argument("", help="Filter pattern (category or name)."),
) -> None:
    """List available pixelfx effects."""
    from .providers.pixelfx import PixelFX

    ws = _ws()
    pfx = PixelFX(ws)
    effects = pfx.list_effects(pattern)
    for eff in effects:
        typer.echo(eff)
    typer.echo(f"\n{len(effects)} effects listed")


@fx_app.command(name="new")
def fx_new(
    fx_id: str = typer.Argument(..., help="Effect ID: <category>/<name>."),
    loop: bool = typer.Option(False, "--loop", help="Scaffold a looping effect."),
) -> None:
    """Scaffold a new procedural effect in project/fx/."""
    from .providers.pixelfx import PixelFX

    ws = _ws()
    pfx = PixelFX(ws)
    target = pfx.new_effect(fx_id, loop=loop)
    typer.echo(f"scaffolded effect: {fx_id} -> {target}")


@fx_app.command(name="check")
def fx_check(
    fx_id: str = typer.Argument(..., help="Effect ID: <category>/<name>."),
) -> None:
    """Verify an effect passes all animation, seam and safety checks."""
    from .providers.pixelfx import PixelFX

    ws = _ws()
    pfx = PixelFX(ws)
    ok, msg = pfx.check(fx_id)
    typer.echo(msg)
    if not ok:
        raise typer.Exit(1)


@fx_app.command(name="render")
def fx_render(
    fx_id: str = typer.Argument(..., help="Effect ID: <category>/<name>."),
    seed: int = typer.Option(0, "--seed", help="Random seed for rendering."),
) -> None:
    """Render and ingest an effect using the master palette into the library."""
    from .providers.pixelfx import PixelFX

    ws = _ws()
    pfx = PixelFX(ws)
    asset = pfx.ingest(fx_id, seed=seed)
    typer.echo(f"rendered and ingested fx: {asset.id} [{asset.status}] ({asset.w}x{asset.h})")
    typer.echo(f"  stored at: {ws.resolve('assets', asset.id)}")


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


@app.command()
def add(
    prompt: str = typer.Argument(..., help="Short description of the sprite to generate."),
    id: str | None = typer.Option(None, "--id", help="Asset ID (kebab-case)."),
    kind: str = typer.Option("still", "--kind", help="Asset kind: still, fx, anim, tile."),
    size: int | None = typer.Option(None, "--size", help="Target square dimensions (default: project.json size, 64)."),
    anchor: str = typer.Option("feet", "--anchor", help="Framing anchor: feet, center, top."),
    seed: int = typer.Option(7, "--seed", help="Random seed for generation."),
    n: int = typer.Option(4, "--n", help="Number of variants to generate."),
    provider: str | None = typer.Option(None, "--provider", help="Generation provider (fake, rdflow)."),
    caption: str = typer.Option("", "--caption", help="Explicit 120-200 word caption override."),
    outline: bool = typer.Option(False, "--outline", help="Add 1px outline to sprite."),
    animate: bool = typer.Option(False, "--animate", help="Synthesize fluid action animations."),
) -> None:
    """Generate, normalize and add a new asset to the project library."""
    from . import pipeline

    ws = _ws()
    if not ws.exists():
        ws.ensure()

    if kind != "still":
        typer.echo(f"error: kind {kind!r} not supported in `add` (use `sfxg fx` for effects)")
        raise typer.Exit(1)

    asset = pipeline.run_add_still(
        ws=ws,
        prompt=prompt,
        asset_id=id,
        caption=caption,
        size=size,
        anchor=anchor,
        seed=seed,
        n=n,
        provider_name=provider,
        outline=outline,
    )
    if animate:
        pipeline.animate_asset(ws, asset.id)
    typer.echo(f"generated asset: {asset.id} [{asset.status}] ({asset.w}x{asset.h})")
    typer.echo(f"  stored at: {ws.resolve('assets', asset.id)}")


@app.command()
def regen(
    asset_id: str = typer.Argument(..., help="Asset ID to regenerate byte-for-byte."),
) -> None:
    """Regenerate an asset byte-for-byte from stored metadata."""
    from . import pipeline

    ws = _ws()
    asset = pipeline.run_regen(ws, asset_id)
    typer.echo(f"regenerated asset: {asset.id} [{asset.status}]")


@app.command()
def review(
    asset_id: str = typer.Argument(..., help="Asset ID to review."),
    vlm: bool = typer.Option(True, "--vlm/--no-vlm", help="Enable VLM triage with local Ollama."),
) -> None:
    """Triage an asset with visual rubric and optional local VLM."""
    from . import pipeline

    ws = _ws()
    report = pipeline.review_asset(ws, asset_id, use_vlm=vlm)
    verdict = report.get("verdict", "unknown").upper()
    score = report.get("score", 0)
    typer.echo(f"review for {asset_id}: {verdict} (score: {score}/100)")
    issues = report.get("issues", [])
    if issues:
        typer.echo("issues found:")
        for iss in issues:
            typer.echo(f"  [{iss.get('severity', 'info')}] {iss.get('what')} ({iss.get('where')})")
    else:
        typer.echo("  no issues found")


@app.command()
def approve(
    asset_id: str = typer.Argument(..., help="Asset ID to approve."),
    note: str = typer.Option("", "--note", help="Optional approval comment."),
) -> None:
    """Approve an asset (human approval gate)."""
    from . import pipeline

    ws = _ws()
    asset = pipeline.approve_asset(ws, asset_id, note=note)
    typer.echo(f"approved asset: {asset.id} [{asset.status}]")


@app.command()
def reject(
    asset_id: str = typer.Argument(..., help="Asset ID to reject."),
    reason: str = typer.Option("", "--reason", help="Reason for rejection."),
) -> None:
    """Reject an asset."""
    from . import pipeline

    ws = _ws()
    asset = pipeline.reject_asset(ws, asset_id, reason=reason)
    typer.echo(f"rejected asset: {asset.id} [{asset.status}]")


@app.command(name="import")
def import_cmd(
    path: Path = typer.Argument(..., help="Path to sprite sheet image to import."),
    grid: int = typer.Option(16, "--grid", help="Grid cell size in pixels for slicing."),
    license: str = typer.Option("CC0", "--license", help="License (e.g. CC0, CC-BY-SA 3.0, GPL 3.0)."),
    credit: str = typer.Option("Kenney", "--credit", help="Author/source credit for attribution."),
    size: int | None = typer.Option(None, "--size", help="Target canvas size (default: project.json size)."),
    kind: str = typer.Option("still", "--kind", help="Asset kind: still, tile, anim."),
    anchor: str = typer.Option("feet", "--anchor", help="Framing anchor: feet, center, top."),
    prefix: str | None = typer.Option(None, "--prefix", help="Asset ID prefix override."),
    outline: bool = typer.Option(False, "--outline", help="Add 1px outline to imported sprites."),
) -> None:
    """Slice, palette-lock and import sprites with full license attribution."""
    from .providers.imports import import_sheet

    ws = _ws()
    try:
        imported = import_sheet(
            ws=ws,
            input_path=path,
            grid=grid,
            target_size=size,
            license=license,
            credit=credit,
            kind=kind,
            anchor=anchor,
            prefix=prefix,
            outline=outline,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"import error: {exc}")
        raise typer.Exit(1) from exc

    typer.echo(f'imported {len(imported)} assets from {path.name} (credited to "{credit}" [{license}])')
    for a in imported[:5]:
        typer.echo(f"  {a.id} [{a.status}] ({a.w}x{a.h})")
    if len(imported) > 5:
        typer.echo(f"  ... and {len(imported) - 5} more")


@app.command()
def export(
    atlas: str = typer.Option("game", "--atlas", help="Atlas name (used for <name>.png and <name>.json)."),
    padding: int = typer.Option(2, "--padding", help="Padding between sprite frames in pixels."),
    extrude: bool = typer.Option(False, "--extrude", help="Duplicate 1px border around frames for filtering."),
) -> None:
    """Pack approved assets into a single texture atlas and generate CREDITS.md."""
    from . import pipeline

    ws = _ws()
    try:
        res = pipeline.export_atlas(ws, atlas_name=atlas, padding=padding, extrude=extrude)
    except (ValueError, RuntimeError) as exc:
        typer.echo(f"export error: {exc}")
        raise typer.Exit(1) from exc

    typer.echo(
        f"exported atlas: {res['atlas']} ({res['width']}x{res['height']}, {res['frames_count']} frames)\n"
        f"  png: {res['png_path']}\n"
        f"  json: {res['json_path']}\n"
        f"  credits: {res['credits_path']}\n"
        f"  assets exported: {res['assets_exported']}"
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Host interface to bind to."),
    port: int = typer.Option(8710, "--port", help="Port to listen on."),
) -> None:
    """Run the local web dashboard and REST API."""
    import uvicorn

    from .server import app as fastapi_app

    typer.echo(f"starting SpriteFXGen dashboard on http://{host}:{port}")
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command()
def batch(
    manifest: Path = typer.Argument(..., help="Path to JSON manifest containing sprite specs."),
    provider: str | None = typer.Option(None, "--provider", help="Provider override (fake, rdflow)."),
) -> None:
    """Execute batch sprite generation from a manifest file with job queue logging."""
    from .queue import parse_manifest, run_batch_sync

    ws = _ws()
    try:
        items = parse_manifest(manifest)
        typer.echo(f"processing batch of {len(items)} items from {manifest.name}...")
        completed = run_batch_sync(ws, items, provider_override=provider)
        typer.echo(f"batch completed successfully: {len(completed)} assets generated")
    except Exception as exc:
        typer.echo(f"batch execution error: {exc}")
        raise typer.Exit(1) from exc


@app.command()
def edit(
    asset_id: str = typer.Argument(..., help="Asset ID to edit or reimport."),
    reimport: Path | None = typer.Option(
        None, "--reimport", help="Path to edited PNG from Pixelorama to normalize and ingest."
    ),
) -> None:
    """Launch Pixelorama for editing or reimport an externally edited sprite."""
    import subprocess

    from . import pixelorama

    ws = _ws()
    aid = config.validate_asset_id(asset_id)
    if reimport is not None:
        try:
            asset = pixelorama.reimport_pixelorama(ws, aid, reimport)
            typer.echo(f"reimported and normalized asset: {asset.id} [{asset.status}]")
        except Exception as exc:
            typer.echo(f"reimport error: {exc}")
            raise typer.Exit(1) from exc
        return

    bin_path = pixelorama.find_pixelorama(ws)
    asset_file = ws.resolve("assets", aid, "00.png")
    if not asset_file.is_file():
        typer.echo(f"error: asset file not found for {aid}")
        raise typer.Exit(1)

    if bin_path:
        typer.echo(f"opening {asset_file.name} in Pixelorama: {bin_path}")
        subprocess.Popen([bin_path, str(asset_file)])
    else:
        typer.echo(f"asset ready for editing at: {asset_file}")
        typer.echo("Pixelorama binary not found on PATH or project.json.")
        typer.echo("After editing, re-import using:")
        typer.echo(f"  sfxg edit {aid} --reimport <path_to_saved.png>")


@app.command()
def animate(
    asset_id: str = typer.Argument(..., help="Asset ID to animate."),
    actions: str = typer.Option(
        "all",
        "--actions",
        help="Actions: idle,afk,walk,run,crouch,jump,attack,hurt,death or 'all'.",
    ),
    fps: int = typer.Option(0, "--fps", help="Override playback FPS for every action (0 = tuned per action)."),
    backend: str | None = typer.Option(
        None, "--backend", help="Animation backend: procedural (rig) or video (local Wan)."
    ),
    video_provider: str | None = typer.Option(None, "--video-provider", help="Video provider: wan or fake."),
    seed: int | None = typer.Option(None, "--seed", help="Override the seed used for video clips."),
) -> None:
    """Synthesize animations with the procedural rig or a local video model."""
    from . import pipeline
    from .imaging.animator import ALL_ACTIONS

    ws = _ws()
    if actions == "all":
        act_list: list[str] = list(ALL_ACTIONS)
    else:
        act_list = [a.strip() for a in actions.split(",") if a.strip()]

    try:
        asset = pipeline.animate_asset(
            ws,
            asset_id,
            actions=act_list,
            fps=fps,
            backend=backend,
            video_provider=video_provider,
            seed=seed,
        )
    except Exception as exc:
        typer.echo(f"animation error: {exc}")
        raise typer.Exit(1) from exc

    typer.echo(f"synthesized animations for {asset.id}:")
    typer.echo(f"  rig: {asset.meta.get('archetype', 'unknown')}")
    for act, info in asset.meta.get("actions", {}).items():
        loop = "loop" if info.get("loop") else "one-shot"
        typer.echo(
            f"  - {act:<8}: {info['frames']} frames @ {info['fps']:g} fps "
            f"({info['duration_ms']}ms avg, {loop})  {info.get('gif', '')}"
        )


@app.command()
def select(
    asset_id: str = typer.Argument(..., help="Asset ID whose hero variant should change."),
    variant: int = typer.Option(..., "--variant", help="Variant index to use as the hero (0-3)."),
) -> None:
    """Override the auto-picked hero variant and rebase previews/actions."""
    from . import pipeline

    ws = _ws()
    try:
        asset = pipeline.select_variant(ws, asset_id, variant)
    except ValueError as exc:
        typer.echo(f"select error: {exc}")
        raise typer.Exit(1) from exc
    typer.echo(f"selected variant {variant} for {asset.id} [{asset.status}]")


if __name__ == "__main__":
    app()
