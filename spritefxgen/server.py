"""FastAPI server for the local dashboard and pipeline REST API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import config, db, pipeline
from .imaging.animator import ACTION_SPECS, ALL_ACTIONS

app = FastAPI(title="SpriteFXGen API", version="0.1.0")
HTML_PATH = Path(__file__).parent / "web" / "index.html"

_listeners: list[asyncio.Queue[dict[str, Any]]] = []


def _ws() -> config.Workspace:
    return config.find_workspace()


def broadcast_event(event: dict[str, Any]) -> None:
    for q in list(_listeners):
        try:
            q.put_nowait(event)
        except Exception:
            pass


class ApproveRequest(BaseModel):
    note: str = ""


class RejectRequest(BaseModel):
    reason: str = ""


class ExportRequest(BaseModel):
    atlas: str = "game"
    padding: int = 2
    extrude: bool = False


class GenerateRequest(BaseModel):
    kind: str = "still"
    prompt: str = ""
    caption: str = ""
    fx_id: str = ""
    size: int | None = None
    anchor: str = "feet"
    seed: int = 7
    n: int = 4
    provider: str | None = None
    outline: bool = False
    animate: bool = False


class AnimateRequest(BaseModel):
    actions: list[str] = Field(default_factory=lambda: list(ALL_ACTIONS))
    fps: int = 0
    backend: str | None = None
    video_provider: str | None = None
    seed: int | None = None


class SelectVariantRequest(BaseModel):
    variant: int


class ExpandRequest(BaseModel):
    prompt: str


@app.get("/")
@app.get("/index.html")
def get_dashboard() -> FileResponse:
    if not HTML_PATH.is_file():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(HTML_PATH)


@app.get("/api/health")
def get_health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/actions")
def get_actions() -> list[dict[str, Any]]:
    """Action catalogue with tuned timing, for the dashboard's Action Studio."""
    return [
        {
            "name": name,
            "frames": spec.frames,
            "fps": spec.fps,
            "loop": spec.loop,
            "note": spec.note,
        }
        for name, spec in ACTION_SPECS.items()
    ]


@app.get("/api/events")
async def events_stream():
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    _listeners.append(queue)

    async def event_generator():
        try:
            yield f"data: {json.dumps({'type': 'connected'})}\n\n"
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except TimeoutError:
                    yield ": ping\n\n"
        finally:
            if queue in _listeners:
                _listeners.remove(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    ws = _ws()
    return ws.load()


@app.post("/api/settings")
def update_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    ws = _ws()
    ws.save(cfg)
    pal = cfg.get("palette")
    if pal and isinstance(pal, dict) and "colors" in pal:
        conn = db.init_db(ws.db_path)
        db.upsert_palette(conn, pal.get("id", "master"), pal.get("id", "master"), pal["colors"])
        conn.close()
    return {"status": "ok", "settings": cfg}


@app.post("/api/expand-prompt")
def expand_prompt_endpoint(req: ExpandRequest) -> dict[str, str]:
    ws = _ws()
    cfg = ws.load()
    cap = pipeline.expand_caption(
        prompt=req.prompt,
        palette=ws.colors(),
        ollama_endpoint=cfg.get("ollama", {}).get("endpoint", "http://127.0.0.1:11434"),
        ollama_model=cfg.get("ollama", {}).get("model", "qwen3-vl:8b"),
    )
    return {"caption": cap}


@app.post("/api/assets/generate")
def generate_asset_endpoint(req: GenerateRequest) -> dict[str, Any]:
    ws = _ws()
    if req.kind == "still":
        if not req.prompt:
            raise HTTPException(status_code=400, detail="prompt required for still generation")
        asset = pipeline.run_add_still(
            ws=ws,
            prompt=req.prompt,
            caption=req.caption,
            size=req.size,
            anchor=req.anchor,
            seed=req.seed,
            n=req.n,
            provider_name=req.provider,
            outline=req.outline,
        )
        if req.animate:
            asset = pipeline.animate_asset(ws, asset.id)
        broadcast_event({"type": "asset", "asset_id": asset.id, "status": asset.status})
        return {
            "status": "ok",
            "asset_id": asset.id,
            "asset_status": asset.status,
            "actions": asset.meta.get("actions", {}),
        }
    elif req.kind == "fx":
        if not req.fx_id:
            raise HTTPException(status_code=400, detail="fx_id required for fx generation")
        from .providers.pixelfx import PixelFX

        pfx = PixelFX(ws)
        asset = pfx.ingest(req.fx_id, seed=req.seed)
        broadcast_event({"type": "asset", "asset_id": asset.id, "status": asset.status})
        return {"status": "ok", "asset_id": asset.id, "asset_status": asset.status}
    else:
        raise HTTPException(status_code=400, detail=f"unsupported generation kind: {req.kind}")


@app.get("/api/assets")
def list_assets(kind: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
    ws = _ws()
    conn = db.init_db(ws.db_path)
    rows = db.list_assets(conn, kind=kind, status=status)
    conn.close()
    return [
        {
            "id": a.id,
            "kind": a.kind,
            "name": a.name,
            "status": a.status,
            "w": a.w,
            "h": a.h,
            "anchor": a.anchor,
            "palette_id": a.palette_id,
            "provider": a.provider,
            "meta": a.meta,
            "path": a.path,
            "created_at": a.created_at,
        }
        for a in rows
    ]


@app.get("/api/assets/{asset_id}")
def get_asset(asset_id: str) -> dict[str, Any]:
    ws = _ws()
    conn = db.init_db(ws.db_path)
    a = db.get_asset(conn, asset_id)
    conn.close()
    if a is None:
        raise HTTPException(status_code=404, detail=f"asset {asset_id!r} not found")
    return {
        "id": a.id,
        "kind": a.kind,
        "name": a.name,
        "status": a.status,
        "w": a.w,
        "h": a.h,
        "anchor": a.anchor,
        "palette_id": a.palette_id,
        "provider": a.provider,
        "meta": a.meta,
        "path": a.path,
        "created_at": a.created_at,
    }


@app.post("/api/assets/{asset_id}/review")
def review_asset(asset_id: str, vlm: bool = True) -> dict[str, Any]:
    ws = _ws()
    try:
        report = pipeline.review_asset(ws, asset_id, use_vlm=vlm)
        return report
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/assets/{asset_id}/approve")
def approve_asset(asset_id: str, req: ApproveRequest = ApproveRequest()) -> dict[str, Any]:
    ws = _ws()
    try:
        asset = pipeline.approve_asset(ws, asset_id, note=req.note)
        broadcast_event({"type": "asset", "asset_id": asset.id, "status": asset.status})
        return {"status": "approved", "asset_id": asset.id}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/assets/{asset_id}/reject")
def reject_asset(asset_id: str, req: RejectRequest = RejectRequest()) -> dict[str, Any]:
    ws = _ws()
    try:
        asset = pipeline.reject_asset(ws, asset_id, reason=req.reason)
        broadcast_event({"type": "asset", "asset_id": asset.id, "status": asset.status})
        return {"status": "rejected", "asset_id": asset.id}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/assets/{asset_id}/animate")
def animate_asset_endpoint(asset_id: str, req: AnimateRequest = AnimateRequest()) -> dict[str, Any]:
    ws = _ws()
    try:
        asset = pipeline.animate_asset(
            ws,
            asset_id,
            actions=req.actions,
            fps=req.fps,
            backend=req.backend,
            video_provider=req.video_provider,
            seed=req.seed,
        )
        broadcast_event({"type": "asset", "asset_id": asset.id, "status": asset.status})
        return {
            "status": "ok",
            "asset_id": asset.id,
            "actions": asset.meta.get("actions", {}),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/assets/{asset_id}/select-variant")
def select_variant_endpoint(asset_id: str, req: SelectVariantRequest) -> dict[str, Any]:
    ws = _ws()
    try:
        asset = pipeline.select_variant(ws, asset_id, req.variant)
        broadcast_event({"type": "asset", "asset_id": asset.id, "status": asset.status})
        return {"status": "ok", "asset_id": asset.id, "selected_variant": req.variant}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/assets/{asset_id}/reviews")
def get_reviews(asset_id: str) -> list[dict[str, Any]]:
    ws = _ws()
    conn = db.init_db(ws.db_path)
    rows = db.list_reviews(conn, asset_id)
    conn.close()
    return [
        {
            "id": r["id"],
            "asset_id": r["asset_id"],
            "reviewer": r["reviewer"],
            "verdict": r["verdict"],
            "issues": json.loads(r["issues_json"]),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


@app.get("/assets/{asset_id}/{filename}")
def get_asset_file(asset_id: str, filename: str) -> FileResponse:
    ws = _ws()
    target = ws.resolve("assets", asset_id, filename)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"file {filename} not found for {asset_id}")
    return FileResponse(target)


@app.post("/api/export")
def export_atlas_endpoint(req: ExportRequest = ExportRequest()) -> dict[str, Any]:
    ws = _ws()
    try:
        res = pipeline.export_atlas(ws, atlas_name=req.atlas, padding=req.padding, extrude=req.extrude)
        return {
            "status": "ok",
            "atlas": res["atlas"],
            "png_path": res["png_path"].relative_to(ws.root).as_posix(),
            "json_path": res["json_path"].relative_to(ws.root).as_posix(),
            "credits_path": res["credits_path"].relative_to(ws.root).as_posix(),
            "assets_exported": res["assets_exported"],
            "frames_count": res["frames_count"],
            "width": res["width"],
            "height": res["height"],
        }
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/atlases")
def list_atlases() -> list[dict[str, Any]]:
    ws = _ws()
    conn = db.init_db(ws.db_path)
    rows = db.list_atlases(conn)
    conn.close()
    return [
        {
            "id": r["id"],
            "name": r["name"],
            "png_path": r["png_path"],
            "json_path": r["json_path"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


@app.get("/api/atlases/{name}")
def get_atlas(name: str) -> dict[str, Any]:
    ws = _ws()
    conn = db.init_db(ws.db_path)
    r = db.get_atlas(conn, name)
    conn.close()
    if r is None:
        raise HTTPException(status_code=404, detail=f"atlas {name!r} not found")
    return {
        "id": r["id"],
        "name": r["name"],
        "png_path": r["png_path"],
        "json_path": r["json_path"],
        "created_at": r["created_at"],
    }


@app.get("/atlases/{filename}")
def get_atlas_file(filename: str) -> FileResponse:
    ws = _ws()
    target = ws.resolve("atlases", filename)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"file {filename} not found in atlases")
    return FileResponse(target)
