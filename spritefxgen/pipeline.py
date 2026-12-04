"""State machine and pipeline runner for asset generation and normalization."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from PIL import Image

from . import config, db
from .imaging.contactsheet import save_asset_previews
from .imaging.normalize import normalize_sprite
from .imaging.palette import palette_hash, parse_palette
from .providers.base import AssetSpec, GeneratedImage, Provider
from .providers.captions import expand_caption
from .providers.fake import FakeProvider

VALID_TRANSITIONS: dict[str, set[str]] = {
    "draft": {"generating", "rejected"},
    "generating": {"normalizing", "rejected"},
    "normalizing": {"review", "rejected"},
    "review": {"approved", "rejected", "draft", "generating"},
    "approved": {"exported", "review", "rejected", "draft", "generating"},
    "rejected": {"draft", "generating"},
    "exported": {"review", "generating"},
}


class StateTransitionError(RuntimeError):
    """Raised when an illegal asset state transition is attempted."""


def transition_status(
    conn: sqlite3.Connection,
    asset_id: str,
    from_status: str,
    to_status: str,
) -> None:
    allowed = VALID_TRANSITIONS.get(from_status, set())
    if to_status not in allowed:
        raise StateTransitionError(f"illegal status transition for {asset_id}: {from_status!r} -> {to_status!r}")
    db.update_asset(conn, asset_id, status=to_status)


def get_provider(name: str, ws: config.Workspace) -> Provider:
    if name == "fake":
        return FakeProvider()
    if name == "rdflow":
        from .providers.rdflow import RDFlowProvider

        vendor_dir = ws.vendor_dir("rdflow")
        return RDFlowProvider(vendor_path=vendor_dir)
    raise ValueError(f"unknown provider: {name!r}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def run_add_still(
    ws: config.Workspace,
    prompt: str,
    asset_id: str | None = None,
    caption: str = "",
    size: int = 32,
    anchor: str = "feet",
    seed: int = 7,
    n: int = 4,
    provider_name: str | None = None,
    outline: bool = False,
) -> db.Asset:
    """Generate, normalize, and save still sprite variants into the workspace."""
    cfg = ws.load()
    chosen_provider = provider_name or cfg.get("provider", "fake")
    aid = config.validate_asset_id(asset_id or config.slug(prompt))

    # Palette
    palette_colors = ws.colors()
    pal_hash = palette_hash(palette_colors)
    pal_arr = parse_palette(palette_colors)

    # Caption
    final_caption = caption or expand_caption(
        prompt=prompt,
        palette=palette_colors,
        seed=seed,
        ollama_endpoint=cfg.get("ollama", {}).get("endpoint", "http://127.0.0.1:11434"),
        ollama_model=cfg.get("ollama", {}).get("model", "qwen3-vl:8b"),
    )

    spec = AssetSpec(
        id=aid,
        prompt=prompt,
        caption=final_caption,
        kind="still",
        size=size,
        w=size,
        h=size,
        anchor=anchor,
        seed=seed,
        n=n,
        palette_id="master",
        palette=palette_colors,
        outline=outline,
    )

    asset_dir = ws.resolve("assets", aid)
    asset_dir.mkdir(parents=True, exist_ok=True)

    conn = db.init_db(ws.db_path)
    try:
        # Check if asset already exists
        existing = db.get_asset(conn, aid)
        if existing is None:
            new_asset = db.Asset(
                id=aid,
                kind="still",
                name=prompt,
                status="draft",
                w=size,
                h=size,
                anchor=anchor,
                palette_id="master",
                provider=chosen_provider,
                meta_json="{}",
                path=str(asset_dir.relative_to(ws.root)),
            )
            db.insert_asset(conn, new_asset)
            current_status = "draft"
        else:
            current_status = existing.status
            if current_status != "draft":
                transition_status(conn, aid, current_status, "draft")
                current_status = "draft"

        # Step 1: Draft -> Generating
        transition_status(conn, aid, current_status, "generating")
        current_status = "generating"

        provider = get_provider(chosen_provider, ws)
        raw_images: list[GeneratedImage] = provider.generate(spec, seed=seed, n=n)

        # Step 2: Generating -> Normalizing
        transition_status(conn, aid, current_status, "normalizing")
        current_status = "normalizing"

        normalized_images: list[Image.Image] = []
        variant_hashes: list[str] = []

        for idx, item in enumerate(raw_images):
            norm_img = normalize_sprite(
                item.image,
                target_w=size,
                target_h=size,
                palette_colors=pal_arr,
                anchor=anchor,
                outline=outline,
            )
            out_file = asset_dir / f"{idx:02d}.png"
            norm_img.save(out_file)
            normalized_images.append(norm_img)
            variant_hashes.append(file_sha256(out_file))

        # Build contact sheets and preview GIF
        save_asset_previews(normalized_images, asset_dir)

        # Update metadata
        meta: dict[str, Any] = {
            "provider": chosen_provider,
            "prompt": prompt,
            "caption": final_caption,
            "seed": seed,
            "n": n,
            "size": size,
            "anchor": anchor,
            "outline": outline,
            "palette_id": "master",
            "palette_hash": pal_hash,
            "variant_hashes": variant_hashes,
        }

        # Step 3: Normalizing -> Review
        transition_status(conn, aid, current_status, "review")
        db.update_asset(
            conn,
            aid,
            status="review",
            provider=chosen_provider,
            meta_json=json.dumps(meta),
            w=size,
            h=size,
            anchor=anchor,
        )

        final_asset = db.get_asset(conn, aid)
        if final_asset is None:
            raise RuntimeError(f"failed to retrieve asset {aid}")
        return final_asset
    finally:
        conn.close()


def run_regen(ws: config.Workspace, asset_id: str) -> db.Asset:
    """Regenerate an asset byte-for-byte from its stored metadata."""
    aid = config.validate_asset_id(asset_id)
    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, aid)
    conn.close()

    if asset is None:
        raise ValueError(f"asset not found: {aid}")

    meta = asset.meta
    provider_name = meta.get("provider", asset.provider)
    prompt = meta.get("prompt", asset.name)
    caption = meta.get("caption", "")
    seed = int(meta.get("seed", 0))
    n = int(meta.get("n", 4))
    size = int(meta.get("size", asset.w))
    anchor = meta.get("anchor", asset.anchor)
    outline = bool(meta.get("outline", False))

    return run_add_still(
        ws=ws,
        prompt=prompt,
        asset_id=aid,
        caption=caption,
        size=size,
        anchor=anchor,
        seed=seed,
        n=n,
        provider_name=provider_name,
        outline=outline,
    )


def review_asset(
    ws: config.Workspace,
    asset_id: str,
    use_vlm: bool = True,
) -> dict[str, Any]:
    """Run VLM / rubric triage and record verdict in reviews table."""
    from .review.vlm import triage_asset

    aid = config.validate_asset_id(asset_id)
    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, aid)
    if asset is None:
        conn.close()
        raise ValueError(f"asset not found: {aid}")

    report = triage_asset(ws, asset, use_ollama=use_vlm)
    db.add_review(
        conn,
        asset_id=aid,
        reviewer="vlm",
        verdict=report["verdict"],
        issues=report["issues"],
    )
    conn.close()
    return report


def approve_asset(
    ws: config.Workspace,
    asset_id: str,
    note: str = "",
) -> db.Asset:
    """Human approval gate: transitions status to approved."""
    aid = config.validate_asset_id(asset_id)
    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, aid)
    if asset is None:
        conn.close()
        raise ValueError(f"asset not found: {aid}")

    transition_status(conn, aid, asset.status, "approved")
    issues = [{"severity": "info", "what": note, "where": "human", "fix": ""}] if note else []
    db.add_review(
        conn,
        asset_id=aid,
        reviewer="human",
        verdict="pass",
        issues=issues,
    )
    final_asset = db.get_asset(conn, aid)
    conn.close()
    if final_asset is None:
        raise RuntimeError(f"failed to load approved asset: {aid}")
    return final_asset


def reject_asset(
    ws: config.Workspace,
    asset_id: str,
    reason: str = "",
) -> db.Asset:
    """Human rejection gate: transitions status to rejected."""
    aid = config.validate_asset_id(asset_id)
    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, aid)
    if asset is None:
        conn.close()
        raise ValueError(f"asset not found: {aid}")

    transition_status(conn, aid, asset.status, "rejected")
    issues = [{"severity": "blocker", "what": reason or "rejected by human", "where": "asset", "fix": "re-generate"}]
    db.add_review(
        conn,
        asset_id=aid,
        reviewer="human",
        verdict="reject",
        issues=issues,
    )
    final_asset = db.get_asset(conn, aid)
    conn.close()
    if final_asset is None:
        raise RuntimeError(f"failed to load rejected asset: {aid}")
    return final_asset
