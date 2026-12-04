"""Programmatic review rubric for sprite and VFX validation."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from .. import config, db
from ..imaging.palette import parse_palette


def evaluate_asset(ws: config.Workspace, asset: db.Asset) -> dict[str, Any]:
    """Run programmatic rubric checks on an asset's images."""
    asset_dir = ws.resolve("assets", asset.id)
    issues: list[dict[str, str]] = []

    # Check artifacts
    for required in ("contact_1x.png", "contact_3x.png", "preview.gif"):
        if not (asset_dir / required).is_file():
            issues.append(
                {
                    "severity": "major",
                    "what": f"missing preview artifact: {required}",
                    "where": "workspace/assets",
                    "fix": "regenerate preview contact sheets and GIF",
                }
            )

    # Check palette compliance
    pal_rgb = parse_palette(ws.colors())
    png_files = sorted(asset_dir.glob("*.png"))

    for png_path in png_files:
        if png_path.name.startswith("contact_"):
            continue
        try:
            img = Image.open(png_path).convert("RGBA")
            arr = np.array(img)
            alpha = arr[:, :, 3]
            opaque = arr[:, :, :3][alpha > 0]
            if len(opaque) > 0 and len(pal_rgb) > 0:
                diff = opaque[:, np.newaxis, :] - pal_rgb[np.newaxis, :, :]
                dist_sq = np.sum(diff.astype(np.int32) ** 2, axis=2)
                min_dist = np.min(dist_sq, axis=1)
                violations = int(np.count_nonzero(min_dist > 0))
                if violations > 0:
                    issues.append(
                        {
                            "severity": "blocker",
                            "what": f"{violations} pixels not matching master palette",
                            "where": png_path.name,
                            "fix": "snap to master palette in normalization",
                        }
                    )
        except Exception as exc:
            issues.append(
                {
                    "severity": "blocker",
                    "what": f"corrupt image file: {exc}",
                    "where": png_path.name,
                    "fix": "regenerate image",
                }
            )

    # Score calculation
    blockers = sum(1 for i in issues if i["severity"] == "blocker")
    majors = sum(1 for i in issues if i["severity"] == "major")

    if blockers > 0:
        verdict = "reject"
        score = max(0, 50 - blockers * 20)
    elif majors > 0:
        verdict = "fix"
        score = max(50, 80 - majors * 15)
    else:
        verdict = "pass"
        score = 100

    return {
        "verdict": verdict,
        "issues": issues,
        "score": score,
    }
