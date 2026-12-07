"""Workspace layout, project settings, id/path validation.

A workspace is the per-game `project/` directory created by `sfxg init`.
Every path used by the app goes through `Workspace.resolve`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

ASSET_ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
FX_ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*/[a-z0-9]+(-[a-z0-9]+)*$")

WORKSPACE_ENV = "SFXG_WORKSPACE"

# Apollo palette by AdamCYounis (CC0), 32 colours, dark to bright within each ramp.
DEFAULT_PALETTE: tuple[str, ...] = (
    "#172038",
    "#253a5e",
    "#3c5e8b",
    "#4f8fba",
    "#73bed3",
    "#a4dddb",
    "#19332d",
    "#25562e",
    "#468232",
    "#75a743",
    "#a8ca58",
    "#d0da91",
    "#4d2b32",
    "#7a4841",
    "#ad7757",
    "#c09473",
    "#d7b594",
    "#e7d5b3",
    "#341c27",
    "#602c2c",
    "#884b2b",
    "#be772b",
    "#de9e41",
    "#e8c170",
    "#241527",
    "#411d31",
    "#752438",
    "#a53030",
    "#cf573c",
    "#da863e",
    "#1e1d39",
    "#402751",
)


class ConfigError(RuntimeError):
    """Bad id, missing workspace file, or a path escaping the workspace."""


def default_config() -> dict:
    return {
        "name": "SpriteFXGen Game",
        # `size` stays 32 for imported packs (M6 contract); characters default to
        # RD Flow's native 64 so detail is not halved.
        "size": 32,
        "character_size": 64,
        "anchor": "feet",
        "provider": "fake",
        "palette": {
            "id": "master",
            "colors": list(DEFAULT_PALETTE),
        },
        "ollama": {
            "endpoint": "http://127.0.0.1:11434",
            "model": "qwen3-vl:8b",
        },
        "vendors": {
            "rdflow": "vendor/rd-flow-64",
            "pixelfx": "vendor/pixelfx",
            "weights": "",
        },
        "pixelorama": "",
        "fps": 12,
        "animation": {
            "backend": "procedural",
            "event_fx": {},
            "video": {
                "provider": "auto",
                "model": "vendor/wan2.2-ti2v-5b",
                "lora": "",
                "comfyui": {
                    "root": "vendor/comfyui-portable/ComfyUI_windows_portable",
                    "url": "http://127.0.0.1:8188",
                    "width": 832,
                    "height": 480,
                    "length": 45,
                    "motion_amplitude": 1.15,
                    "fps": 16,
                    "high_unet": "wan2.2_i2v_high_noise_14B_Q3_K_M.gguf",
                    "low_unet": "wan2.2_i2v_low_noise_14B_Q3_K_M.gguf",
                    "high_lora": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                    "low_lora": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                    "adapter": "wan2.2_animate_adapter_model.safetensors",
                    "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                    "vae": "wan_2.1_vae.safetensors",
                    "steps": 4,
                    "cfg": 1.1,
                    "shift": 5.0,
                    "sampler": "ddim",
                    "scheduler": "simple",
                    "motion_mode": "rigid_loops",
                },
                "width": 480,
                "height": 480,
                "frames": 49,
                "loop_frames": 9,
                "oneshot_frames": 25,
                "steps": 30,
                "guidance": 1.0,
                "candidates": 1,
                "min_base_similarity": 0.60,
                "offload": "sequential",
                "character_fraction": 0.55,
            },
        },
    }


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def project_json(self) -> Path:
        return self.root / "project.json"

    @property
    def palette_hex(self) -> Path:
        return self.root / "palette.hex"

    @property
    def db_path(self) -> Path:
        return self.root / "sfxg.db"

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    @property
    def fx_dir(self) -> Path:
        return self.root / "fx"

    @property
    def atlases_dir(self) -> Path:
        return self.root / "atlases"

    @property
    def credits_file(self) -> Path:
        return self.root / "CREDITS.md"

    @property
    def repo_root(self) -> Path:
        """Where the tool itself lives (vendor/ and this package sit there)."""
        return Path(__file__).resolve().parent.parent

    def exists(self) -> bool:
        return self.project_json.is_file()

    def load(self) -> dict:
        if not self.exists():
            raise ConfigError(f"no workspace at {self.root} (run `sfxg init`)")
        return json.loads(self.project_json.read_text(encoding="utf-8"))

    def save(self, cfg: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.project_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def ensure(self) -> dict:
        """Create the workspace tree and default files. Idempotent."""
        for d in (self.root, self.assets_dir, self.fx_dir, self.atlases_dir):
            d.mkdir(parents=True, exist_ok=True)
        cfg = self.load() if self.exists() else default_config()
        if not self.palette_hex.is_file():
            self.palette_hex.write_text("\n".join(cfg["palette"]["colors"]) + "\n", encoding="utf-8")
        self.save(cfg)
        return cfg

    def colors(self) -> list[str]:
        return list(self.load()["palette"]["colors"])

    def vendor_dir(self, which: str) -> Path:
        """Vendor path from project.json, resolved against the repo root."""
        rel = self.load()["vendors"][which]
        p = Path(rel)
        return p if p.is_absolute() else (self.repo_root / p)

    def resolve(self, *parts: str | Path) -> Path:
        """Join under the workspace and refuse anything that escapes it."""
        target = (self.root / Path(*parts)).resolve()
        base = self.root.resolve()
        if target != base and base not in target.parents:
            raise ConfigError(f"path escapes workspace: {target}")
        return target


def find_workspace(start: Path | None = None) -> Workspace:
    """`SFXG_WORKSPACE` if set, else ./project of cwd (or nearest ancestor)."""
    env = os.environ.get(WORKSPACE_ENV)
    if env:
        return Workspace(Path(env).expanduser().resolve())
    here = (start or Path.cwd()).resolve()
    for d in (here, *here.parents):
        if (d / "project" / "project.json").is_file():
            return Workspace(d / "project")
    return Workspace(here / "project")


def validate_asset_id(asset_id: str) -> str:
    if not ASSET_ID_RE.match(asset_id):
        raise ConfigError(f"invalid asset id {asset_id!r}: kebab-case only")
    return asset_id


def validate_fx_id(fx_id: str) -> str:
    if not FX_ID_RE.match(fx_id):
        raise ConfigError(f"invalid fx id {fx_id!r}: expected <category>/<name> kebab-case")
    return fx_id


def slug(text: str) -> str:
    """A safe kebab-case id stem from free text."""
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48]
    return s or "asset"


def palette_hash(colors: list[str]) -> str:
    norm = ",".join(c.strip().lower() for c in colors)
    return hashlib.sha256(norm.encode()).hexdigest()[:16]
