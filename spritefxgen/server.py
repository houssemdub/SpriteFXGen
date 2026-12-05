"""FastAPI server for the local dashboard and pipeline REST API."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config, db, pipeline

app = FastAPI(title="SpriteFXGen API", version="0.1.0")


def _ws() -> config.Workspace:
    return config.find_workspace()


class ApproveRequest(BaseModel):
    note: str = ""


class RejectRequest(BaseModel):
    reason: str = ""


class ExportRequest(BaseModel):
    atlas: str = "game"
    padding: int = 2
    extrude: bool = False


@app.get("/api/health")
def get_health() -> dict[str, str]:
    return {"status": "ok"}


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
        return {"status": "approved", "asset_id": asset.id}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/assets/{asset_id}/reject")
def reject_asset(asset_id: str, req: RejectRequest = RejectRequest()) -> dict[str, Any]:
    ws = _ws()
    try:
        asset = pipeline.reject_asset(ws, asset_id, reason=req.reason)
        return {"status": "rejected", "asset_id": asset.id}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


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
