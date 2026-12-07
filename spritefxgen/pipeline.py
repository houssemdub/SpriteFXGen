"""State machine and pipeline runner for asset generation and normalization."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from PIL import Image

from . import config, credits, db
from .imaging.animator import (
    ACTION_SPECS,
    ALL_ACTIONS,
    action_fps,
    action_frame_durations,
    analyze_sprite,
    generate_action_suite,
    infer_archetype_hint,
)
from .imaging.contactsheet import make_contact_sheet, save_gif
from .imaging.normalize import normalize_sprite
from .imaging.packer import FrameInput, pack_atlas
from .imaging.palette import palette_hash, parse_palette
from .imaging.quality import pick_best_variant, score_variants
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

        # Build contact sheets showing all generated variants
        c1 = make_contact_sheet(normalized_images, scale=1)
        c1.save(asset_dir / "contact_1x.png")
        c3 = make_contact_sheet(normalized_images, scale=3)
        c3.save(asset_dir / "contact_3x.png")

        # Deterministically pick the cleanest silhouette as the hero variant.
        quality_scores = score_variants(normalized_images)
        selected_variant = pick_best_variant(normalized_images)
        selected_image = normalized_images[selected_variant]

        # Synthesize organic breathing idle motion for preview.gif so the sprite feels alive!
        idle_frames = generate_action_suite(selected_image, actions=["idle"], palette_colors=pal_arr)["idle"]
        save_gif(
            idle_frames,
            asset_dir / "preview.gif",
            duration_ms=action_frame_durations("idle"),
        )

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
            "selected_variant": selected_variant,
            "quality_scores": quality_scores,
            "archetype": analyze_sprite(selected_image, archetype_hint=infer_archetype_hint(prompt)).archetype,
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


def animate_asset(
    ws: config.Workspace,
    asset_id: str,
    actions: list[str] | None = None,
    fps: int = 0,
) -> db.Asset:
    """Synthesize living procedural action animations for an asset.

    ``fps=0`` (the default) uses each action's tuned playback rate.  A positive
    value overrides every action for previews or engine-specific timing.
    """
    aid = config.validate_asset_id(asset_id)
    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, aid)
    if asset is None:
        conn.close()
        raise ValueError(f"asset not found: {aid}")

    asset_dir = ws.resolve(asset.path)
    selected = int(asset.meta.get("selected_variant", 0))
    var_file = asset_dir / f"{selected:02d}.png"
    if not var_file.is_file():
        var_file = asset_dir / "00.png"
    if not var_file.is_file():
        pngs = [
            p
            for p in sorted(asset_dir.glob("*.png"))
            if not p.name.startswith("contact_") and not p.name.startswith("anim_") and p.name != "preview.gif"
        ]
        if not pngs:
            conn.close()
            raise FileNotFoundError(f"no base sprite found for {aid}")
        var_file = pngs[0]

    base_img = Image.open(var_file).convert("RGBA")
    pal_arr = parse_palette(ws.colors())
    target_actions = actions or list(ALL_ACTIONS)
    hint = infer_archetype_hint(f"{asset.name} {asset.meta.get('prompt', '')}")

    suite = generate_action_suite(base_img, actions=target_actions, palette_colors=pal_arr, archetype_hint=hint)

    actions_meta = asset.meta.get("actions", {})
    actions_dir = asset_dir / "actions"
    actions_dir.mkdir(parents=True, exist_ok=True)

    for act_name, frame_list in suite.items():
        act_dir = actions_dir / act_name
        act_dir.mkdir(parents=True, exist_ok=True)

        for idx, f in enumerate(frame_list):
            f.save(act_dir / f"{idx:02d}.png")

        durations = action_frame_durations(act_name, fps)
        gif_path = asset_dir / f"anim_{act_name}.gif"
        save_gif(frame_list, gif_path, duration_ms=durations)

        sheet_1x = make_contact_sheet(frame_list, scale=1)
        sheet_3x = make_contact_sheet(frame_list, scale=3)
        sheet_1x.save(asset_dir / f"anim_{act_name}_sheet_1x.png")
        sheet_3x.save(asset_dir / f"anim_{act_name}_sheet_3x.png")

        spec = ACTION_SPECS[act_name]
        actions_meta[act_name] = {
            "frames": len(frame_list),
            "fps": action_fps(act_name, fps),
            "duration_ms": int(round(sum(durations) / len(durations))),
            "frame_durations_ms": durations,
            "loop": spec.loop,
            "note": spec.note,
            "gif": f"anim_{act_name}.gif",
            "sheet_1x": f"anim_{act_name}_sheet_1x.png",
            "sheet_3x": f"anim_{act_name}_sheet_3x.png",
        }

    # If idle was generated, update the primary preview.gif with tuned timing.
    if "idle" in suite:
        save_gif(
            suite["idle"],
            asset_dir / "preview.gif",
            duration_ms=action_frame_durations("idle", fps),
        )

    meta = asset.meta
    meta["actions"] = actions_meta
    meta["archetype"] = analyze_sprite(base_img, archetype_hint=hint).archetype
    meta.setdefault("selected_variant", selected)
    db.update_asset(conn, aid, meta_json=json.dumps(meta))
    updated_asset = db.get_asset(conn, aid)
    conn.close()
    if updated_asset is None:
        raise RuntimeError(f"failed to reload asset: {aid}")
    return updated_asset


def export_atlas(
    ws: config.Workspace,
    atlas_name: str = "game",
    padding: int = 2,
    extrude: bool = False,
) -> dict[str, Any]:
    """Pack approved assets into an Aseprite json-hash atlas and generate CREDITS.md."""
    conn = db.init_db(ws.db_path)
    try:
        all_assets = db.list_assets(conn)
        exportable = [a for a in all_assets if a.status in ("approved", "exported")]
        if not exportable:
            raise ValueError("no approved assets found to export")

        frames: list[FrameInput] = []

        for asset in exportable:
            asset_dir = ws.resolve(asset.path)
            anchor = asset.anchor or "feet"
            if anchor == "feet":
                default_pivot = (0.5, 1.0)
            elif anchor == "center":
                default_pivot = (0.5, 0.5)
            elif anchor == "top":
                default_pivot = (0.5, 0.0)
            else:
                default_pivot = (0.5, 1.0)

            if asset.kind == "still":
                variant = asset.meta.get("selected_variant", 0)
                var_file = asset_dir / f"{variant:02d}.png"
                if not var_file.is_file():
                    var_file = asset_dir / "00.png"
                if not var_file.is_file():
                    pngs = [
                        p
                        for p in sorted(asset_dir.glob("*.png"))
                        if not p.name.startswith("contact_")
                        and not p.name.startswith("anim_")
                        and p.name != "preview.gif"
                    ]
                    if pngs:
                        var_file = pngs[0]
                    else:
                        continue
                img = Image.open(var_file).convert("RGBA")
                frames.append(
                    FrameInput(
                        id=asset.id,
                        image=img,
                        duration_ms=100,
                        tag=asset.id,
                        pivot=default_pivot,
                    )
                )

                # Export all additional action state frames if synthesized!
                actions_meta = asset.meta.get("actions", {})
                for act_name, act_info in actions_meta.items():
                    act_dir = asset_dir / "actions" / act_name
                    if act_dir.is_dir():
                        act_pngs = sorted(act_dir.glob("*.png"))
                        durations = act_info.get("frame_durations_ms") or [int(act_info.get("duration_ms", 100))]
                        for f_idx, p in enumerate(act_pngs):
                            dur = int(durations[f_idx]) if f_idx < len(durations) else int(durations[-1])
                            frames.append(
                                FrameInput(
                                    id=f"{asset.id}-{act_name} {f_idx}",
                                    image=Image.open(p).convert("RGBA"),
                                    duration_ms=dur,
                                    tag=f"{asset.id}-{act_name}",
                                    pivot=default_pivot,
                                )
                            )

            elif asset.kind == "fx":
                sheet_json_path = asset_dir / "sheet.json"
                sheet_png_path = asset_dir / "sheet.png"
                if sheet_json_path.is_file() and sheet_png_path.is_file():
                    sheet_data = json.loads(sheet_json_path.read_text(encoding="utf-8"))
                    sheet_img = Image.open(sheet_png_path).convert("RGBA")
                    pfx_meta = sheet_data.get("meta", {}).get("pixelfx", {})
                    pfx_pivot = pfx_meta.get("pivot")
                    pivot = (
                        (float(pfx_pivot[0]), float(pfx_pivot[1]))
                        if pfx_pivot and len(pfx_pivot) == 2
                        else default_pivot
                    )

                    fx_frames = sheet_data.get("frames", [])
                    for idx, f in enumerate(fx_frames):
                        rect = f["frame"]
                        crop = sheet_img.crop((rect["x"], rect["y"], rect["x"] + rect["w"], rect["y"] + rect["h"]))
                        dur = int(f.get("duration", 100))
                        frames.append(
                            FrameInput(
                                id=f"{asset.id} {idx}",
                                image=crop,
                                duration_ms=dur,
                                tag=asset.id,
                                pivot=pivot,
                            )
                        )

            elif asset.kind == "anim":
                sheet_json_path = asset_dir / "sheet.json"
                sheet_png_path = asset_dir / "sheet.png"
                if sheet_json_path.is_file() and sheet_png_path.is_file():
                    sheet_data = json.loads(sheet_json_path.read_text(encoding="utf-8"))
                    sheet_img = Image.open(sheet_png_path).convert("RGBA")
                    for idx, f in enumerate(sheet_data.get("frames", [])):
                        rect = f["frame"]
                        crop = sheet_img.crop((rect["x"], rect["y"], rect["x"] + rect["w"], rect["y"] + rect["h"]))
                        dur = int(f.get("duration", 100))
                        frames.append(
                            FrameInput(
                                id=f"{asset.id} {idx}",
                                image=crop,
                                duration_ms=dur,
                                tag=asset.id,
                                pivot=default_pivot,
                            )
                        )
                else:
                    num_pngs = sorted(
                        [
                            p
                            for p in asset_dir.glob("*.png")
                            if not p.name.startswith("contact_") and p.name != "preview.png"
                        ]
                    )
                    cfg = ws.load()
                    fps = int(cfg.get("fps", 12))
                    dur = 1000 // fps if fps > 0 else 100
                    for idx, p in enumerate(num_pngs):
                        frames.append(
                            FrameInput(
                                id=f"{asset.id} {idx}",
                                image=Image.open(p).convert("RGBA"),
                                duration_ms=dur,
                                tag=asset.id,
                                pivot=default_pivot,
                            )
                        )

            elif asset.kind == "tile":
                pngs = [
                    p
                    for p in sorted(asset_dir.glob("*.png"))
                    if not p.name.startswith("contact_") and p.name != "preview.png"
                ]
                if pngs:
                    img = Image.open(pngs[0]).convert("RGBA")
                    frames.append(
                        FrameInput(
                            id=asset.id,
                            image=img,
                            duration_ms=100,
                            tag=asset.id,
                            pivot=(0.0, 0.0),
                        )
                    )

        if not frames:
            raise RuntimeError("no frames extracted from approved assets")

        atlases_dir = ws.resolve("atlases")
        atlases_dir.mkdir(parents=True, exist_ok=True)

        atlas_img, json_data = pack_atlas(
            frames,
            padding=padding,
            extrude=extrude,
            image_filename=f"{atlas_name}.png",
        )

        png_path = atlases_dir / f"{atlas_name}.png"
        json_path = atlases_dir / f"{atlas_name}.json"
        atlas_img.save(png_path)
        json_path.write_text(json.dumps(json_data, indent=2), encoding="utf-8")

        # Generate and save CREDITS.md
        credits_text = credits.generate_credits(exportable)
        credits_path = ws.resolve("CREDITS.md")
        credits_path.write_text(credits_text, encoding="utf-8")
        (atlases_dir / "CREDITS.md").write_text(credits_text, encoding="utf-8")

        # Assert no forbidden files (weights, vendor code, fonts)
        credits.verify_export_safety(atlases_dir)

        # Transition assets approved -> exported
        for a in exportable:
            if a.status == "approved":
                transition_status(conn, a.id, "approved", "exported")

        # Record atlas in DB
        rel_png = png_path.relative_to(ws.root).as_posix()
        rel_json = json_path.relative_to(ws.root).as_posix()
        db.upsert_atlas(conn, name=atlas_name, png_path=rel_png, json_path=rel_json)

        return {
            "atlas": atlas_name,
            "png_path": png_path,
            "json_path": json_path,
            "credits_path": credits_path,
            "assets_exported": len(exportable),
            "frames_count": len(frames),
            "width": atlas_img.width,
            "height": atlas_img.height,
        }
    finally:
        conn.close()
