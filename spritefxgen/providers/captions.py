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


CREATURE_KEYWORDS = {
    "creature",
    "monster",
    "demon",
    "hybrid",
    "dragon",
    "snake",
    "bat",
    "wolf",
    "cat",
    "bird",
    "goblin",
    "knight",
    "warrior",
    "slime",
    "ghost",
    "skeleton",
    "hero",
    "beast",
    "animal",
    "orc",
    "wizard",
    "mage",
    "archer",
    "rogue",
    "zombie",
    "spider",
    "insect",
    "fish",
    "lizard",
    "serpent",
    "golem",
    "fairy",
    "elf",
    "dwarf",
}

WEAPON_KEYWORDS = {
    "sword",
    "dagger",
    "blade",
    "axe",
    "staff",
    "bow",
    "shield",
    "armor",
    "helm",
    "spear",
    "wand",
    "hammer",
    "mace",
    "crossbow",
    "scythe",
    "gauntlet",
    "ring",
    "amulet",
}

CONTAINER_KEYWORDS = {
    "potion",
    "flask",
    "bottle",
    "jar",
    "vial",
    "chalice",
    "cup",
    "beaker",
}


def generate_offline_caption(
    prompt: str,
    palette_colors: list[str] | None = None,
) -> str:
    """Generate a high-quality 120-180 word RD Flow caption based on subject type."""
    # If the user already provided a detailed description (30+ words), keep it!
    words = prompt.strip().split()
    if len(words) >= 30:
        return prompt.strip()

    clean = re.sub(r"[^a-zA-Z0-9 ]+", " ", prompt).strip().lower()
    subject = clean or "item"
    subject_words = set(subject.split())

    color_names = "deep navy, emerald green, warm amber, and pale cream"
    if palette_colors and len(palette_colors) >= 4:
        color_names = "rich tones of " + ", ".join(palette_colors[:4])

    if any(k in subject_words for k in CREATURE_KEYWORDS):
        sentences = [
            f"A standalone {subject} stands in the centre of the frame, facing directly forward.",
            f"The head of the {subject} sits at the top with distinct features, sharp horns or ears, and focused eyes.",
            "The body is compact and well-defined, showing muscular contours and textured skin or scales.",
            "Limbs, wings, or appendages extend outward naturally in a stable resting posture.",
            "Subtle highlights catch the upper edges of the form, while soft ambient shadows define the lower folds.",
            f"The rendering displays crisp pixel art detailing in {color_names} with minimal visual noise.",
            "The subject stands upright facing front with a clear silhouette and balanced proportions.",
            "It sits squarely in the middle of the frame and fills roughly two thirds of the canvas height.",
            "The whole subject is visible with a clear margin on every side and nothing cut off.",
            "The background is transparent.",
            "Rendered with crisp dark outlines, clean stepping, soft ramps, and no dithering.",
            f"The palette is limited to {color_names} hues.",
        ]
    elif any(k in subject_words for k in WEAPON_KEYWORDS):
        sentences = [
            f"A standalone {subject} rests upright in the centre of the frame.",
            f"The primary body of the {subject} features a solid silhouette with polished metallic and grip materials.",
            "The upper section tapers to a sharp defined tip catching a bright diagonal gleam of light.",
            "The crossguard and central grip are wrapped cleanly with darker contrasting tones.",
            "Soft highlights trace the left edge while subtle shading defines the volume on the right.",
            f"The materials show smooth surfaces rendered using {color_names} with clean pixel clusters.",
            "The weapon faces forward in a clean display view, perfectly centered and balanced.",
            "It sits squarely in the middle of the frame and occupies most of the vertical space.",
            "The whole subject is visible with a clear margin on every side and nothing cut off.",
            "The background is transparent.",
            "Rendered with crisp dark outlines, clean stepping, soft ramps, and no dithering.",
            f"The palette is strictly limited to the {color_names} tones.",
        ]
    elif any(k in subject_words for k in CONTAINER_KEYWORDS):
        sentences = [
            f"A small glass {subject} stands upright in the centre of the frame.",
            f"The {subject} features a rounded bulbous body that tapers upward into a narrow neck.",
            "A short wooden cork stopper sits flush on top, shaded with warm darker tones.",
            "Inside, glowing liquid fills the lower two thirds of the container with smooth horizontal surface.",
            "Reflections and soft highlights run along the curved left edge catching subtle overhead light.",
            f"The materials show a glass surface rendered using {color_names} with minimal visual noise.",
            "The subject stands upright facing directly forward in a clean frontal view.",
            "It sits squarely in the middle of the frame and occupies most of the vertical space.",
            "The whole subject is visible with a clear margin on every side and nothing cut off.",
            "The background is transparent.",
            "Rendered with crisp dark outlines, clean stepping, soft ramps, and no dithering.",
            f"The palette is strictly limited to the {color_names} tones.",
        ]
    else:
        sentences = [
            f"A standalone {subject} stands in the centre of the frame, facing forward.",
            f"The {subject} has a distinct, solid silhouette with clean iconic proportions.",
            "The upper portion shows defined contours and crisp edges with subtle highlights.",
            "The main body holds solid volume with smooth transitions and clearly readable pixel shapes.",
            "A gentle light source from the upper left illuminates the primary surfaces with soft shading.",
            f"The textures display a clean finish rendered in {color_names} without random stray pixels.",
            "The subject stands upright facing directly forward in a clean frontal view.",
            "It sits squarely in the middle of the frame and occupies most of the vertical space.",
            "The whole subject is visible with a clear margin on every side and nothing cut off.",
            "The background is transparent.",
            "Rendered with crisp dark outlines, clean stepping, soft ramps, and no dithering.",
            f"The palette is strictly limited to the {color_names} tones.",
        ]

    caption = " ".join(sentences)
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
