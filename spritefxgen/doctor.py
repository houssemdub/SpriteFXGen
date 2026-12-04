"""`sfxg doctor`: environment, vendor and weight checks.

Every check returns a `Check`; the CLI prints them and exits non-zero if a required one fails.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config

MIN_VRAM_GB = 8.0


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True

    def line(self) -> str:
        mark = "ok  " if self.ok else "FAIL"
        tag = "" if self.required else "  (optional)"
        return f"[{mark}] {self.name}: {self.detail}{tag}"


def _python(ws: config.Workspace) -> Check:
    v = sys.version_info
    ok = v >= (3, 11)
    return Check("python", ok, f"{v.major}.{v.minor}.{v.micro} (need >= 3.11)")


def _node(ws: config.Workspace) -> Check:
    node = shutil.which("node")
    if not node:
        return Check("node", False, "not found on PATH (need >= 20 for pixelfx)")
    out = subprocess.run([node, "--version"], capture_output=True, text=True, check=False).stdout.strip()
    major = int(out.lstrip("v").split(".")[0]) if out.startswith("v") else 0
    return Check("node", major >= 20, f"{node} {out}")


def _torch(ws: config.Workspace) -> tuple[Check, Check]:
    """Two checks: torch itself, and CUDA + VRAM."""
    try:
        import torch  # noqa: PLC0415 - optional heavy import
    except Exception as exc:  # noqa: BLE001 - report whatever the import says
        return Check("torch", False, f"not importable: {exc}"), Check("cuda", False, "no torch, no CUDA")
    if not torch.cuda.is_available():
        return Check("torch", True, torch.__version__), Check(
            "cuda", False, f"torch {torch.__version__} sees no CUDA device"
        )
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    ok = vram >= MIN_VRAM_GB
    return Check("torch", True, torch.__version__), Check(
        "cuda", ok, f"{name}, {vram:.1f} GB VRAM (need >= {MIN_VRAM_GB:.0f})"
    )


def _ffmpeg(ws: config.Workspace) -> Check:
    exe = shutil.which("ffmpeg")
    return Check("ffmpeg", bool(exe), exe or "not found; preview.gif cannot be built", required=False)


def _vendors(ws: config.Workspace) -> list[Check]:
    out = []
    for which, marker in (("rdflow", "rdflow/pipeline.py"), ("pixelfx", "tools/render.mjs")):
        try:
            root = ws.vendor_dir(which)
        except Exception as exc:  # noqa: BLE001 - config may be malformed
            out.append(Check(f"vendor {which}", False, f"config error: {exc}"))
            continue
        if not (root / marker).is_file():
            out.append(Check(f"vendor {which}", False, f"missing {root / marker} (clone it, see AGENTS.md)"))
            continue
        commit = ""
        if (root / ".git").exists():
            res = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            commit = res.stdout.strip()
        out.append(Check(f"vendor {which}", True, f"{root}" + (f" @ {commit}" if commit else " (not a git clone)")))
    return out


def _weights(ws: config.Workspace) -> Check:
    try:
        local = ws.load()["vendors"].get("weights") or ""
    except Exception:  # noqa: BLE001 - workspace missing is reported elsewhere
        local = ""
    if local and Path(local).is_file():
        return Check("weights", True, str(local))
    default_hf = Path.home() / ".cache/huggingface"
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", default_hf)) / "hub")
    hits = sorted(hub.glob("models--Retro-Diffusion--rd-flow-64/snapshots/*/rd-flow-64.safetensors"))
    if hits:
        return Check("weights", True, f"{hits[-1]} ({hits[-1].stat().st_size / 1024**2:.0f} MB)")
    return Check(
        "weights", False, "RD Flow weights not downloaded (first `sfxg add` with provider=rdflow fetches them)"
    )


def _files(ws: config.Workspace) -> list[Check]:
    out = []
    for path, label in (
        (ws.palette_hex, "palette.hex"),
        (ws.db_path, "sfxg.db"),
    ):
        out.append(Check(label, path.is_file(), str(path)))
    return out


def run(ws: config.Workspace) -> list[Check]:
    torch_check, cuda_check = _torch(ws)
    checks = [
        _python(ws),
        _node(ws),
        torch_check,
        cuda_check,
        *_vendors(ws),
        _weights(ws),
        _ffmpeg(ws),
        *_files(ws),
    ]
    return checks


def as_json(checks: list[Check]) -> str:
    return json.dumps([asdict(c) for c in checks], indent=2)


def all_green(checks: list[Check]) -> bool:
    return all(c.ok for c in checks if c.required)
