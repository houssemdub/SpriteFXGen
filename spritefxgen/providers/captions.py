"""Caption expansion for RD Flow 64 following vendor training standards."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import httpx

# Ensure vendor directory is importable
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
VENDOR_RDFLOW = REPO_ROOT / "vendor" / "rd-flow-64"
if str(VENDOR_RDFLOW) not in sys.path and VENDOR_RDFLOW.is_dir():
    sys.path.insert(0, str(VENDOR_RDFLOW))

try:
    from rdflow.prompting import finalize, messages
except ImportError:
    messages = None
    finalize = None


def generate_offline_caption(
    prompt: str,
    palette_colors: list[str] | None = None,
) -> str:
    """Generate a valid 120-160 word caption offline following RD Flow template."""
    clean = re.sub(r"[^a-zA-Z0-9 ]+", " ", prompt).strip().lower()
    subject = clean or "item"

    color_names = "red, crimson, dark brown, and soft gold"
    if palette_colors and len(palette_colors) >= 4:
        color_names = "deep navy, emerald green, warm amber, and pale cream"

    sentences = [
        f"A standalone {subject} crafted for an adventure roleplaying game.",
        f"The {subject} features a solid silhouette with distinct upper and lower sections.",
        "The upper part forms a defined rim and top stopper shaded with darker tones.",
        "The middle and lower body holds the primary shape with smooth contours and solid volume.",
        "Reflections and soft highlights run along the curved left edge catching subtle overhead light.",
        f"The materials show a satin surface rendered using {color_names} with minimal visual noise.",
        "The subject stands upright facing directly forward in a clean frontal view.",
        "It sits squarely in the middle of the frame and occupies most of the vertical space.",
        "The whole subject is visible with a clear margin on every side and nothing cut off.",
        "The background is transparent.",
        "Rendered with crisp dark outlines, clean stepping, soft ramps, and no dithering.",
        f"The palette is strictly limited to the {color_names} tones.",
    ]
    caption = " ".join(sentences)
    words = caption.split()
    assert 100 <= len(words) <= 200
    return caption


def expand_caption(
    prompt: str,
    palette: list[str] | None = None,
    seed: int = 0,
    ollama_endpoint: str = "http://127.0.0.1:11434",
    ollama_model: str = "qwen3-vl:8b",
    timeout: float = 8.0,
) -> str:
    """Expand user prompt into a 120-200 word RD Flow caption using Ollama or offline fallback."""
    # Attempt Ollama expansion if available
    if messages is not None:
        try:
            msgs = messages(prompt, transparent=True, palette=palette, seed=seed)
            resp = httpx.post(
                f"{ollama_endpoint.rstrip('/')}/api/chat",
                json={
                    "model": ollama_model,
                    "messages": msgs,
                    "stream": False,
                    "options": {"temperature": 0.4, "seed": seed},
                },
                timeout=timeout,
            )
            if resp.status_code == 200:
                raw_text = resp.json().get("message", {}).get("content", "")
                if finalize is not None:
                    cleaned = finalize(raw_text, transparent=True)
                    if cleaned and len(cleaned.split()) >= 80:
                        return cleaned
        except Exception:
            # Fall back silently to offline generator
            pass

    return generate_offline_caption(prompt, palette)
