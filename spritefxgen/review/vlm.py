"""VLM-based triage using localhost Ollama vision model, with rubric fallback."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx

from .. import config, db
from .rubric import evaluate_asset


def encode_image_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


VLM_SYSTEM_PROMPT = """You are a senior pixel art art director reviewing generated game sprites and VFX.
Review the provided contact sheet at 1x and 3x scale against these rubric points:
1. Silhouette: clear readable outline, no speckle noise.
2. Palette: consistent colors, no muddy blending.
3. Framing: centered, proper feet/center anchor, not cut off.
4. Animation / variants: smooth progression, no teleporting parts.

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


def triage_asset(
    ws: config.Workspace,
    asset: db.Asset,
    use_ollama: bool = True,
    timeout: float = 10.0,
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

    try:
        images_b64 = [encode_image_base64(c1_path)]
        if c3_path.is_file():
            images_b64.append(encode_image_base64(c3_path))

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": VLM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Review this asset: '{asset.name}' (kind: {asset.kind}, size: {asset.w}x{asset.h}).",
                    "images": images_b64,
                },
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1},
        }

        resp = httpx.post(f"{endpoint.rstrip('/')}/api/chat", json=payload, timeout=timeout)
        if resp.status_code == 200:
            content = resp.json().get("message", {}).get("content", "")
            data = json.loads(content)
            if "verdict" in data and "issues" in data:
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
    except Exception:
        # Fall back to programmatic rubric if Ollama is unreachable
        pass

    return programmatic
