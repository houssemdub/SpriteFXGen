"""PixelFX provider: author, render, check, and ingest procedural VFX."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from .. import config, db
from ..imaging.contactsheet import save_asset_previews
from ..imaging.palette import make_ramp, palette_hash


class PixelFXError(RuntimeError):
    """Raised when a pixelfx tool fails."""


class PixelFX:
    def __init__(self, ws: config.Workspace):
        self.ws = ws
        self.vendor_dir = ws.vendor_dir("pixelfx")
        self.node = shutil.which("node")
        if not self.node:
            raise PixelFXError("node not found on PATH (need Node >= 20 for pixelfx)")

    def _run_node(self, script: str, *args: str) -> subprocess.CompletedProcess[str]:
        script_path = self.vendor_dir / script
        cmd = [self.node, str(script_path), *args]
        return subprocess.run(
            cmd,
            cwd=str(self.vendor_dir),
            capture_output=True,
            text=True,
            check=False,
        )

    def sync_to_vendor(self, fx_id: str) -> None:
        """Copy authored effect from project/fx/<category>/<name>.js to vendor/."""
        cat, name = fx_id.split("/", 1)
        src = self.ws.fx_dir / cat / f"{name}.js"
        dst = self.vendor_dir / "src" / "fx" / cat / f"{name}.js"
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def sync_from_vendor(self, fx_id: str) -> None:
        """Copy effect from vendor to project/fx/<category>/<name>.js."""
        cat, name = fx_id.split("/", 1)
        src = self.vendor_dir / "src" / "fx" / cat / f"{name}.js"
        dst = self.ws.fx_dir / cat / f"{name}.js"
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def list_effects(self, pattern: str = "") -> list[str]:
        args = ["tools/list.mjs"]
        if pattern:
            args.append(pattern)
        res = self._run_node(*args)
        if res.returncode != 0:
            raise PixelFXError(f"tools/list.mjs failed: {res.stderr}")
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip() and not line.startswith("244")]
        return lines

    def new_effect(self, fx_id: str, loop: bool = False) -> Path:
        config.validate_fx_id(fx_id)
        args = ["tools/new.mjs", fx_id]
        if loop:
            args.append("--loop")
        res = self._run_node(*args)
        if res.returncode != 0:
            raise PixelFXError(f"tools/new.mjs failed: {res.stderr or res.stdout}")
        self.sync_from_vendor(fx_id)
        cat, name = fx_id.split("/", 1)
        return self.ws.fx_dir / cat / f"{name}.js"

    def check(self, fx_id: str) -> tuple[bool, str]:
        config.validate_fx_id(fx_id)
        self.sync_to_vendor(fx_id)
        res = self._run_node("tools/check.mjs", fx_id)
        out = (res.stdout + "\n" + res.stderr).strip()
        return res.returncode == 0, out

    def render(
        self,
        fx_id: str,
        ramp: list[str] | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Render effect with sheet output and return parsed sheet metadata."""
        config.validate_fx_id(fx_id)
        self.sync_to_vendor(fx_id)

        # Gate: check must pass before rendering leaves generating
        ok, check_msg = self.check(fx_id)
        if not ok:
            raise PixelFXError(f"pixelfx check failed for {fx_id}:\n{check_msg}")

        color_ramp = ramp or make_ramp(self.ws.colors(), n=8)
        opts_json = json.dumps({"palette": color_ramp, "seed": seed})

        cmd_args = ["tools/render.mjs", fx_id, "--sheet", "--opts", opts_json]
        res = self._run_node(*cmd_args)
        if res.returncode != 0:
            raise PixelFXError(f"tools/render.mjs failed:\n{res.stderr or res.stdout}")

        cat, name = fx_id.split("/", 1)
        record_dir = self.vendor_dir / "records" / cat / name
        sheet_png = record_dir / f"{name}.png"
        sheet_json = record_dir / f"{name}.json"
        contact_png = record_dir / "contact.png"

        if not sheet_png.is_file() or not sheet_json.is_file():
            raise PixelFXError(f"expected render files missing in {record_dir}")

        data = json.loads(sheet_json.read_text(encoding="utf-8"))
        return {
            "data": data,
            "sheet_png": sheet_png,
            "sheet_json": sheet_json,
            "contact_png": contact_png,
            "ramp": color_ramp,
        }

    def ingest(
        self,
        fx_id: str,
        ramp: list[str] | None = None,
        seed: int = 0,
    ) -> db.Asset:
        """Full pipeline: draft -> generating -> check & render -> normalizing -> review -> DB."""
        from .. import pipeline

        config.validate_fx_id(fx_id)
        cat, name = fx_id.split("/", 1)
        asset_id = f"{cat}-{name}"

        conn = db.init_db(self.ws.db_path)
        existing = db.get_asset(conn, asset_id)
        if existing is None:
            new_asset = db.Asset(
                id=asset_id,
                kind="fx",
                name=fx_id,
                status="draft",
                w=0,
                h=0,
                anchor="center",
                palette_id="master",
                provider="pixelfx",
                meta_json="{}",
                path=f"assets/{asset_id}",
            )
            db.insert_asset(conn, new_asset)
            status = "draft"
        else:
            status = existing.status
            if status != "draft":
                pipeline.transition_status(conn, asset_id, status, "draft")
                status = "draft"

        # Transition: draft -> generating
        pipeline.transition_status(conn, asset_id, status, "generating")
        status = "generating"

        # Check and render
        rendered = self.render(fx_id, ramp=ramp, seed=seed)
        data = rendered["data"]
        meta_px = data.get("meta", {}).get("pixelfx", {})

        # Transition: generating -> normalizing
        pipeline.transition_status(conn, asset_id, status, "normalizing")
        status = "normalizing"

        asset_dir = self.ws.resolve("assets", asset_id)
        asset_dir.mkdir(parents=True, exist_ok=True)

        # Copy sheet files to library
        dest_sheet_png = asset_dir / "sheet.png"
        dest_sheet_json = asset_dir / "sheet.json"
        shutil.copy2(rendered["sheet_png"], dest_sheet_png)
        shutil.copy2(rendered["sheet_json"], dest_sheet_json)

        # Build contact sheets and preview GIF
        # If contact.png exists, read it
        if rendered["contact_png"].is_file():
            c1_img = Image.open(rendered["contact_png"]).convert("RGBA")
            c1_img.save(asset_dir / "contact_1x.png")
            c3_img = c1_img.resize((c1_img.width * 3, c1_img.height * 3), resample=Image.Resampling.NEAREST)
            c3_img.save(asset_dir / "contact_3x.png")

        # Slice frames from sheet for preview GIF
        frames_meta = data.get("frames", [])
        sheet_img = Image.open(dest_sheet_png).convert("RGBA")
        extracted_frames = []
        for f in frames_meta[:16]:  # max 16 sample frames for preview GIF
            rect = f["frame"]
            crop_box = (rect["x"], rect["y"], rect["x"] + rect["w"], rect["y"] + rect["h"])
            extracted_frames.append(sheet_img.crop(crop_box))

        if extracted_frames:
            save_asset_previews(extracted_frames, asset_dir, gif_duration_ms=100)

        frame_size = meta_px.get("frameSize", [0, 0])
        w, h = int(frame_size[0]), int(frame_size[1])

        meta: dict[str, Any] = {
            "provider": "pixelfx",
            "fx_id": fx_id,
            "seed": seed,
            "palette_id": "master",
            "palette_hash": palette_hash(self.ws.colors()),
            "ramp": rendered["ramp"],
            "pixelfx": meta_px,
        }

        # Transition: normalizing -> review
        pipeline.transition_status(conn, asset_id, status, "review")
        db.update_asset(
            conn,
            asset_id,
            status="review",
            w=w,
            h=h,
            meta_json=json.dumps(meta),
        )

        final_asset = db.get_asset(conn, asset_id)
        conn.close()
        if final_asset is None:
            raise RuntimeError(f"failed to load asset {asset_id}")
        return final_asset
