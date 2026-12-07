"""VLM-based triage using localhost Ollama vision model, with rubric fallback."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import httpx

from .. import config, db
from .rubric import evaluate_asset

logger = logging.getLogger(__name__)

# A cold Qwen3-VL load routinely takes longer than the old 10 second budget.
DEFAULT_TIMEOUT = 120.0


def encode_image_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


VLM_SYSTEM_PROMPT = """You are a senior pixel art art director reviewing generated game sprites and VFX.
Review the provided contact sheet at 1x and 3x scale plus any action filmstrips against these rubric points:
1. Silhouette: clear readable outline, no speckle noise.
2. Palette: consistent colors, no muddy blending.
3. Framing: centered, proper feet/center anchor, not cut off.
4. Variants: consistent character identity across the four candidates.
5. Animation: check each action filmstrip for foot sliding (planted feet must not drift),
   loop seam continuity (the first and last frame of a looping action must connect cleanly),
   empty end frames, and teleporting or detached limbs.

Respond ONLY with valid JSON in this exact structure:
{
  "verdict": "pass" | "fix" | "reject",
  "score": 0-100,
  "issues": [
    {
      "severity": "blocker" | "major" | "minor",
      "what": "concise description of issue",
      "where": "frame or region",
      "fix": "actionable instruction"
    }
  ]
}
"""


def _action_filmstrips(asset_dir: Path, meta: dict[str, Any]) -> list[tuple[str, Path]]:
    """Action 1x sheets, in metadata order, for animation and loop review."""
    sheets: list[tuple[str, Path]] = []
    for name, info in meta.get("actions", {}).items():
        rel = info.get("sheet_1x") or f"anim_{name}_sheet_1x.png"
        path = asset_dir / rel
        if path.is_file():
            sheets.append((name, path))
    return sheets


def triage_asset(
    ws: config.Workspace,
    asset: db.Asset,
    use_ollama: bool = True,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Run VLM triage via Ollama on localhost; fallback to programmatic rubric."""
    cfg = ws.load()
    endpoint = cfg.get("ollama", {}).get("endpoint", "http://127.0.0.1:11434")
    model = cfg.get("ollama", {}).get("model", "qwen3-vl:8b")

    asset_dir = ws.resolve("assets", asset.id)
    c1_path = asset_dir / "contact_1x.png"
    c3_path = asset_dir / "contact_3x.png"

    # Run programmatic check first
    programmatic = evaluate_asset(ws, asset)

    if not use_ollama or not c1_path.is_file():
        return programmatic

    action_sheets = _action_filmstrips(asset_dir, asset.meta)

    try:
        images_b64 = [encode_image_base64(c1_path)]
        if c3_path.is_file():
            images_b64.append(encode_image_base64(c3_path))
        images_b64.extend(encode_image_base64(path) for _name, path in action_sheets)

        user_text = f"Review this asset: '{asset.name}' (kind: {asset.kind}, size: {asset.w}x{asset.h})."
        if action_sheets:
            names = ", ".join(name for name, _path in action_sheets)
            user_text += (
                f" Animation filmstrips are included for: {names}."
                " Inspect every filmstrip for foot sliding, loop seam continuity"
                " (compare the first and last frame of looping actions),"
                " and teleporting or detached limbs."
            )

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": VLM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": user_text,
                    "images": images_b64,
                },
            ],
            "format": "json",
            "stream": False,
            "keep_alive": 0,  # unload before RD Flow needs the GPU
            "options": {"temperature": 0.1},
        }

        resp = httpx.post(f"{endpoint.rstrip('/')}/api/chat", json=payload, timeout=timeout)
        if resp.status_code != 200:
            logger.warning("Ollama triage returned HTTP %s; using the programmatic rubric", resp.status_code)
            return programmatic

        content = resp.json().get("message", {}).get("content", "")
        data = json.loads(content)
        if "verdict" not in data or "issues" not in data:
            logger.warning("Ollama triage returned malformed JSON; using the programmatic rubric")
            return programmatic

        # Merge programmatic issues
        merged_issues = list(data.get("issues", [])) + programmatic.get("issues", [])
        worst_verdict = (
            "reject"
            if (data["verdict"] == "reject" or programmatic["verdict"] == "reject")
            else ("fix" if (data["verdict"] == "fix" or programmatic["verdict"] == "fix") else "pass")
        )
        return {
            "verdict": worst_verdict,
            "score": min(int(data.get("score", 100)), int(programmatic.get("score", 100))),
            "issues": merged_issues,
        }
    except (httpx.HTTPError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        # Cold model loads, connection resets and malformed replies are expected;
        # make the fallback visible instead of silently pretending the VLM ran.
        logger.warning("Ollama triage failed (%s); using the programmatic rubric", exc)

    return programmatic
