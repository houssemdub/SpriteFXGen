"""State machine and pipeline runner for asset generation and normalization."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from PIL import Image

from . import config, credits, db
from .imaging.animator import (
    ACTION_CANVAS_PIVOT,
    ACTION_SPECS,
    ALL_ACTIONS,
    action_canvas_size,
    action_fps,
    action_frame_durations,
    action_timing_durations,
    analyze_sprite,
    animation_events,
    generate_action_suite,
    infer_archetype_hint,
)
from .imaging.contactsheet import make_contact_sheet, save_gif
from .imaging.normalize import normalize_sprite
from .imaging.packer import FrameInput, pack_atlas
from .imaging.palette import palette_hash, parse_palette
from .imaging.quality import rank_variants, score_variants
from .imaging.video import VideoQualityError, VideoResult, process_video
from .providers.base import AssetSpec, GeneratedImage, Provider
from .providers.captions import expand_caption
from .providers.fake import FakeProvider
from .providers.wan import KEY_COLOR, get_video_provider

logger = logging.getLogger("spritefxgen.pipeline")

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
    size: int | None = None,
    anchor: str = "feet",
    seed: int = 7,
    n: int = 4,
    provider_name: str | None = None,
    outline: bool = False,
) -> db.Asset:
    """Generate, normalize, and save still sprite variants into the workspace."""
    cfg = ws.load()
    size = int(size or cfg.get("character_size", cfg.get("size", 64)))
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

        # Deterministically rank silhouettes; side-view characters drop symmetry
        # and gain points for separated legs and grounded feet.
        archetype_hint = infer_archetype_hint(prompt)
        quality_scores = score_variants(normalized_images, archetype=archetype_hint)
        candidate_ranking = rank_variants(normalized_images, archetype=archetype_hint, top=3)
        selected_variant = candidate_ranking[0]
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
            "candidate_ranking": candidate_ranking,
            "candidates": [{"variant": index, "score": quality_scores[index]["score"]} for index in candidate_ranking],
            "quality_scores": quality_scores,
            "archetype": analyze_sprite(selected_image, archetype_hint=archetype_hint).archetype,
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
    # Animation metadata lives beside the still metadata, so re-render the same
    # action suite (and fps override) instead of silently dropping it.
    stored_actions = [name for name in meta.get("actions", {}) if name in ACTION_SPECS]
    animation_fps = int(meta.get("animation_fps", 0))
    stored_raw_clips = dict(meta.get("raw_clips", {}))
    stored_backend = str(meta.get("animation_backend", "procedural"))

    regenerated = run_add_still(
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
    if stored_actions:
        if stored_raw_clips:
            # run_add_still rebuilds the still metadata; put the raw clips back
            # so replay can rebuild video actions without another Wan run.
            conn = db.init_db(ws.db_path)
            current = db.get_asset(conn, aid)
            if current is not None:
                restored = current.meta
                restored["raw_clips"] = stored_raw_clips
                restored["animation_backend"] = stored_backend
                db.update_asset(conn, aid, meta_json=json.dumps(restored))
            conn.close()
        regenerated = animate_asset(ws, aid, actions=stored_actions, fps=animation_fps, backend="replay")
    return regenerated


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


def _frame_hash(frame: Image.Image) -> str:
    return hashlib.sha256(frame.convert("RGBA").tobytes()).hexdigest()


def _save_raw_clip(
    asset_dir: Path,
    action: str,
    frames: list[Image.Image],
    provider_meta: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Persist the raw video frames so regen can rebuild without calling Wan again."""
    raw_dir = asset_dir / "raw" / action
    raw_dir.mkdir(parents=True, exist_ok=True)
    for stale in raw_dir.glob("*.png"):
        stale.unlink()
    hashes: list[str] = []
    for index, frame in enumerate(frames):
        path = raw_dir / f"{index:03d}.png"
        frame.convert("RGBA").save(path)
        hashes.append(_frame_hash(frame))
    clip_hash = hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()
    entry = {
        "dir": f"raw/{action}",
        "frames": len(frames),
        "hash": clip_hash,
        "frame_hashes": hashes,
        "provider": provider_meta,
        "settings": settings,
    }
    (raw_dir / "clip.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
    return entry


def _load_raw_clip(asset_dir: Path, entry: dict[str, Any]) -> list[Image.Image]:
    raw_dir = asset_dir / str(entry.get("dir", ""))
    paths = sorted(raw_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"raw clip missing: {raw_dir}")
    return [Image.open(path).convert("RGBA") for path in paths]


def animate_asset(
    ws: config.Workspace,
    asset_id: str,
    actions: list[str] | None = None,
    fps: int = 0,
    backend: str | None = None,
    video_provider: str | None = None,
    seed: int | None = None,
) -> db.Asset:
    """Synthesize action animations using the procedural rig or a local video model.

    ``backend`` is ``procedural``, ``video`` or ``replay``.  ``replay`` rebuilds
    video actions from stored raw clips without touching the GPU, which is what
    ``regen`` uses.  ``fps=0`` keeps each action's tuned playback rate.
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
    palette_colors = ws.colors()
    pal_arr = parse_palette(palette_colors)
    target_actions = actions or list(ALL_ACTIONS)
    hint = infer_archetype_hint(f"{asset.name} {asset.meta.get('prompt', '')}")
    canvas_size = action_canvas_size(max(base_img.width, base_img.height))
    reference_image: Image.Image | None = None

    cfg = ws.load()
    animation_cfg = cfg.get("animation") or {}
    chosen_backend = (backend or animation_cfg.get("backend") or "procedural").lower()
    if chosen_backend not in ("procedural", "video", "replay"):
        conn.close()
        raise ValueError(f"unknown animation backend: {chosen_backend}")
    base_seed = int(seed if seed is not None else asset.meta.get("seed", 0))
    if chosen_backend in ("video", "replay"):
        reference_image = generate_action_suite(
            base_img,
            actions=["idle"],
            palette_colors=pal_arr,
            archetype_hint=hint,
            canvas_size=canvas_size,
            pivot=ACTION_CANVAS_PIVOT,
        )["idle"][0]
    provider = None
    provider_meta: dict[str, Any] = {}
    if chosen_backend in ("video", "replay") and video_provider != "none":
        if chosen_backend == "video":
            provider = get_video_provider(video_provider, ws)
            provider_meta = provider.metadata()
    provider_name = getattr(provider, "name", "procedural") if provider is not None else "procedural"
    character_size = max(base_img.width, base_img.height) if provider_name == "comfyui" else canvas_size

    actions_meta = dict(asset.meta.get("actions", {}))
    raw_clips = dict(asset.meta.get("raw_clips", {}))
    actions_dir = asset_dir / "actions"
    actions_dir.mkdir(parents=True, exist_ok=True)

    try:
        for index, act_name in enumerate(target_actions):
            spec = ACTION_SPECS[act_name]
            frames: list[Image.Image] | None = None
            video_result: VideoResult | None = None
            backend_used = "procedural"
            raw_entry = raw_clips.get(act_name)
            action_video_cfg = dict(animation_cfg.get("video") or {})
            comfy_cfg = action_video_cfg.get("comfyui") or {}
            motion_setting = str(comfy_cfg.get("motion_mode", "rigid_loops"))
            motion_mode = "rigid" if spec.loop and motion_setting in ("rigid", "rigid_loops") else "render"
            # Rigid transfer uses the AI clip only as a motion reference and keeps
            # the base sprite's exact pixels. One-shots need pose changes that a
            # rigid puppet cannot express, so they stay procedural for colour fidelity.
            video_for_action = spec.loop or motion_setting != "rigid_loops"

            if chosen_backend == "video" and provider is not None and video_for_action:
                try:
                    video_cfg = action_video_cfg
                    frame_setting = "loop_frames" if spec.loop else "oneshot_frames"
                    if getattr(provider, "name", "") == "comfyui":
                        num_frames = int((video_cfg.get("comfyui") or {}).get("length", 45))
                    else:
                        num_frames = int(video_cfg.get(frame_setting, 9 if spec.loop else 25))
                    candidates = max(1, int(video_cfg.get("candidates", 1)))
                    min_similarity = float(video_cfg.get("min_base_similarity", 0.60)) if spec.loop else 0.0
                    best: tuple[VideoResult, list[Image.Image], int] | None = None
                    for candidate in range(candidates):
                        candidate_seed = base_seed + index + candidate * 100_003
                        clip = provider.generate_clip(
                            base_img,
                            act_name,
                            seed=candidate_seed,
                            num_frames=num_frames,
                        )
                        try:
                            result = process_video(
                                clip,
                                act_name,
                                target_size=character_size,
                                character_size=character_size,
                                canvas_size=canvas_size,
                                palette_colors=palette_colors,
                                key_color=KEY_COLOR,
                                pivot=ACTION_CANVAS_PIVOT,
                                loop=spec.loop,
                                color_reference=base_img,
                                reference_image=reference_image,
                                min_base_similarity=min_similarity,
                                color_stabilize=provider_name != "comfyui",
                                median_cleanup=provider_name != "comfyui",
                                motion_mode=motion_mode,
                            )
                        except VideoQualityError as exc:
                            logger.warning("video candidate %s rejected for %s/%s: %s", candidate, aid, act_name, exc)
                            continue
                        if best is None or result.stability > best[0].stability:
                            best = (result, clip, candidate_seed)
                    if best is None:
                        raise VideoQualityError(f"all {candidates} video candidates drifted for {act_name}")
                    video_result, clip, used_seed = best
                    raw_entry = _save_raw_clip(
                        asset_dir,
                        act_name,
                        clip,
                        provider_meta,
                        {
                            **video_cfg,
                            "seed": used_seed,
                            "num_frames": num_frames,
                            "candidates": candidates,
                            "target_size": character_size,
                            "character_size": character_size,
                            "canvas_size": canvas_size,
                            "pivot": list(ACTION_CANVAS_PIVOT),
                            "key_color": list(KEY_COLOR),
                            "min_base_similarity": min_similarity,
                            "color_stabilize": provider_name != "comfyui",
                            "median_cleanup": provider_name != "comfyui",
                            "motion_mode": motion_mode,
                        },
                    )
                    raw_clips[act_name] = raw_entry
                    frames = video_result.frames
                    backend_used = "video"
                except (RuntimeError, ValueError, OSError, ImportError) as exc:
                    logger.warning("video backend failed for %s/%s: %s", aid, act_name, exc)
                    frames = None
            elif chosen_backend == "replay" and raw_entry and video_for_action:
                try:
                    clip = _load_raw_clip(asset_dir, raw_entry)
                    replay_settings = raw_entry.get("settings", {})
                    replay_pivot = tuple(replay_settings.get("pivot", ACTION_CANVAS_PIVOT))
                    replay_key = tuple(replay_settings.get("key_color", KEY_COLOR))
                    replay_similarity = float(replay_settings.get("min_base_similarity", 0.60)) if spec.loop else 0.0
                    replay_character = int(
                        replay_settings.get("character_size", replay_settings.get("target_size", canvas_size))
                    )
                    replay_canvas = int(replay_settings.get("canvas_size", canvas_size))
                    video_result = process_video(
                        clip,
                        act_name,
                        target_size=replay_character,
                        character_size=replay_character,
                        canvas_size=replay_canvas,
                        palette_colors=palette_colors,
                        key_color=replay_key,
                        pivot=(float(replay_pivot[0]), float(replay_pivot[1])),
                        loop=spec.loop,
                        color_reference=base_img,
                        reference_image=reference_image,
                        min_base_similarity=replay_similarity,
                        color_stabilize=bool(replay_settings.get("color_stabilize", True)),
                        median_cleanup=bool(replay_settings.get("median_cleanup", True)),
                        motion_mode=str(replay_settings.get("motion_mode", motion_mode)),
                    )
                    frames = video_result.frames
                    backend_used = "video"
                except (OSError, ValueError, VideoQualityError) as exc:
                    logger.warning("raw clip replay failed for %s/%s: %s", aid, act_name, exc)
                    frames = None

            if frames is None:
                frames = generate_action_suite(
                    base_img,
                    actions=[act_name],
                    palette_colors=pal_arr,
                    archetype_hint=hint,
                    canvas_size=canvas_size,
                    pivot=ACTION_CANVAS_PIVOT,
                )[act_name]
                backend_used = (
                    "procedural-fallback"
                    if chosen_backend == "video" and video_for_action and provider is not None
                    else "procedural"
                )

            events = animation_events(act_name, len(frames))
            event_fx = dict(animation_cfg.get("event_fx") or {})
            if backend_used == "video" and event_fx:
                # Video frames have no hand-plotted garnish; composite the
                # configured pixelfx layer on its gameplay event instead.
                event_names = {str(event["name"]) for event in events}
                wanted = {name: fx_id for name, fx_id in event_fx.items() if name in event_names}
                if wanted:
                    try:
                        from .imaging.eventfx import composite_events, extract_sheet_frames
                        from .providers.pixelfx import PixelFX

                        pfx = PixelFX(ws)
                        effects = {}
                        for event_name, fx_id in wanted.items():
                            rendered = pfx.render(str(fx_id), seed=base_seed)
                            effects[event_name] = extract_sheet_frames(rendered["sheet_png"], rendered["sheet_json"])
                        frames = composite_events(frames, events, effects)
                    except (RuntimeError, OSError, ValueError) as exc:
                        logger.warning("event fx unavailable for %s/%s: %s", aid, act_name, exc)

            act_dir = actions_dir / act_name
            act_dir.mkdir(parents=True, exist_ok=True)
            for stale in act_dir.glob("*.png"):
                stale.unlink()
            for frame_index, frame in enumerate(frames):
                frame.save(act_dir / f"{frame_index:02d}.png")

            durations = action_timing_durations(act_name, len(frames), fps)
            gif_path = asset_dir / f"anim_{act_name}.gif"
            save_gif(frames, gif_path, duration_ms=durations)

            make_contact_sheet(frames, scale=1).save(asset_dir / f"anim_{act_name}_sheet_1x.png")
            make_contact_sheet(frames, scale=3).save(asset_dir / f"anim_{act_name}_sheet_3x.png")

            info: dict[str, Any] = {
                "frames": len(frames),
                "fps": action_fps(act_name, fps),
                "duration_ms": int(round(sum(durations) / len(durations))),
                "frame_durations_ms": durations,
                "loop": spec.loop,
                "events": events,
                "note": spec.note,
                "backend": backend_used,
                "gif": f"anim_{act_name}.gif",
                "sheet_1x": f"anim_{act_name}_sheet_1x.png",
                "sheet_3x": f"anim_{act_name}_sheet_3x.png",
            }
            if backend_used == "video" and video_result is not None:
                info.update(
                    {
                        "source_frames": video_result.source_frames,
                        "seam_difference": video_result.seam_difference,
                        "key_poses": list(video_result.key_poses),
                        "pivot": list(video_result.pivot),
                        "source_fps": float(provider_meta.get("fps", 24)),
                        "timing": "video",
                        "stability": video_result.stability,
                        "stable_frames": video_result.stable_frames,
                        "trimmed": video_result.trimmed,
                        "stability_scores": list(video_result.stability_scores),
                        "base_similarity": video_result.base_similarity,
                        "motion_mode": motion_mode,
                    }
                )
                if raw_entry:
                    info["raw_clip"] = {"dir": raw_entry["dir"], "hash": raw_entry["hash"]}
            else:
                info["timing"] = "procedural"
            actions_meta[act_name] = info

            if act_name == "idle":
                save_gif(frames, asset_dir / "preview.gif", duration_ms=durations)
    finally:
        if provider is not None:
            provider.unload()

    meta = asset.meta
    meta["actions"] = actions_meta
    meta["animation_fps"] = fps
    used_video = any(info.get("backend") == "video" for info in actions_meta.values())
    if used_video:
        meta["animation_backend"] = "video"
    elif chosen_backend == "video":
        meta["animation_backend"] = "procedural-fallback"
    elif chosen_backend == "replay":
        meta["animation_backend"] = "procedural"
    else:
        meta["animation_backend"] = chosen_backend
    meta["action_canvas"] = {"w": canvas_size, "h": canvas_size, "pivot": list(ACTION_CANVAS_PIVOT)}
    meta["archetype"] = analyze_sprite(base_img, archetype_hint=hint).archetype
    meta["raw_clips"] = raw_clips
    if provider is not None:
        meta["video_model"] = provider_meta
    meta.setdefault("selected_variant", selected)
    db.update_asset(conn, aid, meta_json=json.dumps(meta))
    updated_asset = db.get_asset(conn, aid)
    conn.close()
    if updated_asset is None:
        raise RuntimeError(f"failed to reload asset: {aid}")
    return updated_asset


def select_variant(ws: config.Workspace, asset_id: str, variant: int) -> db.Asset:
    """Human override of the auto-picked hero variant; rebases previews and actions."""
    aid = config.validate_asset_id(asset_id)
    conn = db.init_db(ws.db_path)
    asset = db.get_asset(conn, aid)
    if asset is None:
        conn.close()
        raise ValueError(f"asset not found: {aid}")

    meta = asset.meta
    hashes = meta.get("variant_hashes", [])
    if variant < 0 or (hashes and variant >= len(hashes)):
        conn.close()
        raise ValueError(f"variant {variant} out of range for {aid}")
    asset_dir = ws.resolve(asset.path)
    var_file = asset_dir / f"{variant:02d}.png"
    if not var_file.is_file():
        conn.close()
        raise ValueError(f"variant file not found: {var_file.name}")

    meta["selected_variant"] = variant
    meta["selection_source"] = "human"
    db.update_asset(conn, aid, meta_json=json.dumps(meta))
    conn.close()

    stored_actions = [name for name in meta.get("actions", {}) if name in ACTION_SPECS]
    if stored_actions:
        stored_backend = str(meta.get("animation_backend", "procedural"))
        if stored_backend == "replay":
            stored_backend = "video"
        return animate_asset(
            ws,
            aid,
            actions=stored_actions,
            fps=int(meta.get("animation_fps", 0)),
            backend=stored_backend,
        )

    base_img = Image.open(var_file).convert("RGBA")
    idle_frames = generate_action_suite(base_img, actions=["idle"], palette_colors=parse_palette(ws.colors()))["idle"]
    save_gif(idle_frames, asset_dir / "preview.gif", duration_ms=action_frame_durations("idle"))
    conn = db.init_db(ws.db_path)
    updated = db.get_asset(conn, aid)
    conn.close()
    if updated is None:
        raise RuntimeError(f"failed to reload asset: {aid}")
    return updated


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

            canvas_meta = asset.meta.get("action_canvas") or {}
            canvas_pivot = canvas_meta.get("pivot")
            action_pivot = (
                (float(canvas_pivot[0]), float(canvas_pivot[1]))
                if isinstance(canvas_pivot, list) and len(canvas_pivot) == 2
                else default_pivot
            )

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
                        act_loop = act_info.get("loop")
                        if act_loop is None and act_name in ACTION_SPECS:
                            act_loop = ACTION_SPECS[act_name].loop
                        events_by_frame: dict[int, list[str]] = {}
                        for event in act_info.get("events", []):
                            events_by_frame.setdefault(int(event.get("frame", 0)), []).append(
                                str(event.get("name", ""))
                            )
                        for f_idx, p in enumerate(act_pngs):
                            dur = int(durations[f_idx]) if f_idx < len(durations) else int(durations[-1])
                            frames.append(
                                FrameInput(
                                    id=f"{asset.id}-{act_name} {f_idx}",
                                    image=Image.open(p).convert("RGBA"),
                                    duration_ms=dur,
                                    tag=f"{asset.id}-{act_name}",
                                    pivot=action_pivot,
                                    loop=act_loop,
                                    events=tuple(events_by_frame.get(f_idx, ())),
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
