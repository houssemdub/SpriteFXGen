"""Caption expansion for RD Flow 64 following vendor training standards.

Captions follow the vendor's order: subject, parts top to bottom, pose/view,
composition, transparent background, rendering and palette.  They are plain
present-tense prose, 120-200 words, and deliberately avoid the words the model
was never trained on ("pixel art", "sprite", "image", "64x64").
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import httpx

from ..imaging.palette import parse_palette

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
    "fox",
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
    "harpy",
    "imp",
    "troll",
    "yeti",
    "phoenix",
    "griffin",
    "unicorn",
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
    "armour",
    "helm",
    "helmet",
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
    "elixir",
    "tonic",
}

QUADRUPED_KEYWORDS = {
    "fox",
    "wolf",
    "cat",
    "dog",
    "horse",
    "deer",
    "boar",
    "lizard",
    "tiger",
    "lion",
    "bear",
    "hound",
    "cow",
    "pig",
    "rabbit",
    "mount",
}

WINGED_KEYWORDS = {
    "bat",
    "dragon",
    "harpy",
    "phoenix",
    "griffin",
    "fairy",
    "winged",
    "wings",
    "wyvern",
    "drake",
}

BLOB_KEYWORDS = {
    "slime",
    "blob",
    "jelly",
    "ooze",
    "pudding",
    "gel",
    "goo",
}

BUILDING_KEYWORDS = {
    "house",
    "tower",
    "castle",
    "hut",
    "temple",
    "shrine",
    "forge",
    "well",
    "gate",
    "bridge",
    "mill",
    "lighthouse",
}

_COLOR_NAMES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("black", (0, 0, 0)),
    ("charcoal", (38, 38, 38)),
    ("deep navy", (23, 32, 56)),
    ("navy blue", (37, 58, 94)),
    ("steel blue", (60, 94, 139)),
    ("sky blue", (79, 143, 186)),
    ("cyan", (115, 190, 211)),
    ("pale aqua", (164, 221, 219)),
    ("dark forest green", (25, 51, 45)),
    ("forest green", (37, 86, 46)),
    ("moss green", (70, 130, 50)),
    ("leaf green", (117, 167, 67)),
    ("lime green", (168, 202, 88)),
    ("pale yellow-green", (208, 218, 145)),
    ("dark brown", (77, 43, 50)),
    ("chestnut brown", (122, 72, 65)),
    ("warm brown", (173, 119, 87)),
    ("tan", (192, 148, 115)),
    ("pale tan", (215, 181, 148)),
    ("cream", (231, 213, 179)),
    ("dark maroon", (52, 28, 39)),
    ("deep red", (96, 44, 44)),
    ("rust red", (136, 75, 43)),
    ("orange", (190, 119, 43)),
    ("amber", (222, 158, 65)),
    ("gold", (232, 193, 112)),
    ("dark purple", (36, 21, 39)),
    ("plum", (65, 29, 49)),
    ("crimson", (117, 36, 56)),
    ("red", (165, 48, 48)),
    ("coral", (207, 87, 60)),
    ("light orange", (218, 134, 62)),
    ("midnight blue", (30, 29, 57)),
    ("violet", (64, 39, 81)),
    ("white", (245, 245, 245)),
)

_FORBIDDEN = re.compile(r"\b(pixel art|pixelated|pixel|sprite|64x64|image|picture)\b", re.IGNORECASE)


def _nearest_color_name(rgb: tuple[int, int, int]) -> str:
    return min(
        _COLOR_NAMES,
        key=lambda item: (item[1][0] - rgb[0]) ** 2 + (item[1][1] - rgb[1]) ** 2 + (item[1][2] - rgb[2]) ** 2,
    )[0]


def _palette_phrase(palette_colors: list[str] | None) -> str:
    """Turn the master palette into a short list of plain colour words."""
    if not palette_colors:
        return "warm mid-tones with dark shadows and a few pale highlights"
    try:
        palette = parse_palette(palette_colors)
    except ValueError:
        return "warm mid-tones with dark shadows and a few pale highlights"
    if len(palette) == 0:
        return "warm mid-tones with dark shadows and a few pale highlights"
    lum = palette[:, 0].astype(float) * 0.2126 + palette[:, 1] * 0.7152 + palette[:, 2] * 0.0722
    order = list(range(len(palette)))
    order.sort(key=lambda i: lum[i])
    picks = [order[0], order[len(order) // 3], order[(2 * len(order)) // 3], order[-1]]
    names: list[str] = []
    for idx in picks:
        name = _nearest_color_name(tuple(int(v) for v in palette[idx]))
        if name not in names:
            names.append(name)
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _word_count(text: str) -> int:
    return len(text.split())


def _fit_word_count(sentences: list[str], rng: random.Random, target: int = 140) -> str:
    """Pad or trim to the 120-200 word band RD Flow was trained on."""
    padding = [
        "The form reads clearly as a single object, with no stray or detached details.",
        "Its edges are crisp and deliberate, and every surface is filled with solid colour.",
        "A gentle light from the upper left picks out the top edges and leaves the lower areas in soft shadow.",
        "The colours stay consistent across the whole object, with small accents drawing the eye to the centre.",
        "There is no scenery, no ground and no cast shadow around the subject.",
        "The shape stays readable from a distance and the smaller details never crowd the main silhouette.",
    ]
    rng.shuffle(padding)
    text = " ".join(sentences)
    while _word_count(text) < 120 and padding:
        text = text + " " + padding.pop()
    # Keep only complete sentences and stay under the vendor's 200-word ceiling.
    if _word_count(text) > 200:
        kept: list[str] = []
        for sentence in text.split(". "):
            candidate = " ".join(kept + [sentence]).strip()
            if not candidate.endswith("."):
                candidate += "."
            if _word_count(candidate) > 200:
                break
            kept.append(sentence)
        text = " ".join(kept)
        if not text.endswith("."):
            text += "."
    return _FORBIDDEN.sub("", text).replace("  ", " ").strip()


def _indefinite(subject: str) -> str:
    return ("An " if subject[:1].lower() in "aeiou" else "A ") + subject


_SIDE_VIEW_KEYWORDS = (QUADRUPED_KEYWORDS | WINGED_KEYWORDS | CREATURE_KEYWORDS) - BLOB_KEYWORDS


def _wants_side_view(prompt: str) -> bool:
    words = set(re.findall(r"[a-z0-9]+", prompt.lower()))
    return bool(words & _SIDE_VIEW_KEYWORDS)


def _ensure_side_view(text: str, prompt: str) -> str:
    """Animation rigs assume a right-facing side view; enforce it in Ollama output too."""
    if not _wants_side_view(prompt):
        return text
    lowered = text.lower()
    if "side view" in lowered or "from the side" in lowered:
        return text
    addition = " The subject is shown in a full side view, facing to the right, with its limbs held clear of the torso."
    if _word_count(text + addition) <= 200:
        return text + addition
    return text


def _quadruped_caption(subject: str, colors: str, rng: random.Random) -> list[str]:
    return [
        f"{_indefinite(subject)} stands on four slender legs in the centre of the frame, "
        "shown from the side and facing to the right.",
        "The head is at the front of the body, with two pointed ears, bright eyes and a narrow muzzle.",
        "The neck slopes down into a lean, level back that runs straight toward the hindquarters.",
        "The chest is deep and the belly tucks up slightly before the hips.",
        "Four long legs support the body, with clear gaps between the legs and between the legs and the torso.",
        "Each paw ends in small dark claws and rests flat on the ground.",
        "A long bushy tail sweeps out behind the body and curves upward at the tip.",
        "The whole animal is visible, centred and filling most of the frame width.",
        "The whole subject is visible with a clear margin on every side and nothing cut off.",
        "The background is transparent.",
        f"The fur uses {colors}, with a pale chest and muzzle, darker tones along the back "
        "and bright highlights on the tail.",
        "A dark outline surrounds the body, and flat two-tone shading keeps every surface crisp and readable.",
    ]


def _winged_caption(subject: str, colors: str, rng: random.Random) -> list[str]:
    return [
        f"{_indefinite(subject)} hovers in the centre of the frame with both wings spread wide, "
        "shown from the side and facing to the right.",
        "The head sits at the top of the body, with two bright eyes, a short muzzle and upright ears or horns.",
        "The torso is compact and rounded, narrowing toward the hips.",
        "Two broad wings extend from the shoulders, their membranes stretched between clear dark fingers.",
        "The wing edges are scalloped, with the longest fingers reaching toward the sides of the frame.",
        "Two small clawed feet hang below the body, clearly separated from the torso and tucked close together.",
        "The whole creature is centred and fills most of the frame width without touching the edges.",
        "The whole subject is visible with a clear margin on every side and nothing cut off.",
        "The background is transparent.",
        f"The body and wings use {colors}, with darker membranes, pale highlights "
        "on the leading edges and bright eyes.",
        "A dark outline surrounds the silhouette, and simple two-tone shading "
        "gives the wings a clear folded structure.",
    ]


def _blob_caption(subject: str, colors: str, rng: random.Random) -> list[str]:
    lowered = subject.lower()
    if any(word in lowered for word in ("moss", "mushroom", "cap", "plant", "leaf")):
        top_detail = "A few tiny mossy specks and a small rounded cap sit on the top of the head."
    else:
        top_detail = "A smooth rounded highlight sits on the top of the head, catching the light."
    sentences = [
        f"{_indefinite(subject)} rests in the centre of the frame, facing directly forward.",
        "The body is one smooth, glossy mound of jelly with a wide base and a gently domed top.",
        "The surface is semi-transparent, with soft internal swirls and a few small round bubbles.",
        "Two small glowing eyes look forward from the upper front of the body.",
        "The body meets the ground in a soft rounded puddle, with three small drips along the bottom edge.",
        "There are no arms, legs or wings; the whole creature is a single rounded mass.",
        top_detail,
        "The whole creature is centred and fills roughly the middle third of the frame.",
        "The whole subject is visible with a clear margin on every side and nothing cut off.",
        "The background is transparent.",
        f"The jelly uses {colors}, with brighter highlights on the upper left and deeper tones near the base.",
        "A dark outline surrounds the body, and soft two-tone shading gives the jelly a clear, wet volume.",
    ]
    return sentences


def _creature_caption(subject: str, colors: str, rng: random.Random) -> list[str]:
    pose = rng.choice(
        [
            "stands upright in the centre of the frame, shown in a full side view and facing to the right",
            "stands squarely in the middle of the frame in a calm, grounded side view facing to the right",
            "rests in a stable upright stance, shown from the side with the body turned to the right",
        ]
    )
    sentences = [
        f"{_indefinite(subject)} {pose}.",
        "The head sits at the top of the body, with a clearly defined face, two bright eyes and a strong brow.",
        "The shoulders are broad and the torso is compact, tapering toward a narrow waist.",
        "Both arms hang at the sides but are held slightly away from the torso, "
        "ending in small hands with visible fingers.",
        "Two sturdy legs support the body, with a clear gap between them and both feet planted flat on the ground.",
        "The full silhouette is clean and readable against the empty space around it.",
        "The subject is centred and fills roughly two thirds of the frame height, with even space on both sides.",
        "The whole subject is visible with a clear margin on every side and nothing cut off.",
        "The background is transparent.",
        f"The surfaces use {colors}, with soft shading on the left and darker tones in the folds and creases.",
        "A dark outline surrounds the body, and simple two-tone shading gives every surface a solid, readable volume.",
    ]
    lowered = subject.lower()
    if any(word in lowered for word in ("wing", "wings", "bat", "dragon", "harpy", "phoenix", "griffin", "fairy")):
        sentences.insert(
            5,
            "Two broad wings extend from the shoulders, their membranes stretched between clear dark fingers.",
        )
    if any(word in lowered for word in ("tail", "fox", "wolf", "cat", "lizard", "serpent", "snake")):
        sentences.insert(
            6,
            "A long tail extends behind the body in a gentle curve, ending in a clearly shaped tip.",
        )
    if any(word in lowered for word in ("sword", "blade", "axe", "spear", "staff", "wand")):
        sentences.insert(
            6,
            "One hand grips a simple weapon held upright beside the body, its shape clearly separated from the torso.",
        )
    return sentences


def _weapon_caption(subject: str, colors: str, rng: random.Random) -> list[str]:
    upper = rng.choice(["rises straight upward", "points toward the top of the frame", "stands upright"])
    return [
        f"{_indefinite(subject)} rests upright in the centre of the frame, its tip {upper}.",
        "The main body is long and solid, with a clean taper from the wide base to a sharply defined point.",
        "The upper section shows a bright polished surface with a narrow diagonal highlight along one edge.",
        "The middle of the weapon is wrapped with a darker grip marked by small even bands.",
        "A simple crossguard extends to both sides, its ends squared and clearly separated from the blade.",
        "The lower end finishes in a rounded pommel with a small central stud.",
        "The whole weapon faces forward in a clean display view, perfectly centred and balanced.",
        "It fills most of the vertical space with even empty margins on every side.",
        "The whole subject is visible with a clear margin on every side and nothing cut off.",
        "The background is transparent.",
        f"The materials use {colors}, with bright highlights on the upper left and deeper shadow along the right.",
        "A dark outline surrounds the object, and simple two-tone shading keeps every plane clearly readable.",
    ]


def _container_caption(subject: str, colors: str, rng: random.Random) -> list[str]:
    return [
        f"A small glass {subject} stands upright in the centre of the frame, facing forward.",
        "The body is rounded and bulbous, widening at the middle before tapering into a short narrow neck.",
        "A small cork stopper sits flush on top, its surface marked with faint darker lines.",
        "Inside, liquid fills the lower two thirds of the container with a flat horizontal surface below the neck.",
        "Small bubbles rise through the liquid, and a few darker swirls settle near the bottom.",
        "A bright vertical highlight runs down the left side of the glass, catching the overhead light.",
        "The base is flat and stable, with a thin darker rim around the bottom edge.",
        "The container is centred and fills roughly the middle third of the frame, surrounded by empty space.",
        "The whole subject is visible with a clear margin on every side and nothing cut off.",
        "The background is transparent.",
        f"The glass and liquid use {colors}, with pale reflections on the curved edges "
        "and deeper tones in the interior.",
        "A dark outline surrounds the container, and soft shading gives the round body a clear sense of volume.",
    ]


def _building_caption(subject: str, colors: str, rng: random.Random) -> list[str]:
    return [
        f"A compact {subject} stands alone in the centre of the frame, viewed from the front.",
        "The structure rises from a solid stone base with a wide, clearly defined foundation.",
        "The main walls are straight and even, with a small dark doorway at the lower centre.",
        "A steep roof covers the top, its edges overhanging the walls on both sides.",
        "One narrow window sits on each side of the door, with simple frames and dark interiors.",
        "A short chimney or finial rises from the highest point of the roof.",
        "The whole building is visible, centred and filling most of the frame height.",
        "The whole subject is visible with a clear margin on every side and nothing cut off.",
        "The background is transparent.",
        f"The stone, wood and roof materials use {colors}, with soft shading "
        "on the left and deeper tones on the right.",
        "A dark outline separates every plane, and flat two-tone shading keeps the structure crisp and readable.",
    ]


def _item_caption(subject: str, colors: str, rng: random.Random) -> list[str]:
    return [
        f"A standalone {subject} rests in the centre of the frame, facing directly forward.",
        "The object has a clear top, middle and base, with a solid silhouette that reads at a glance.",
        "The upper portion is narrower and ends in a simple, well-defined edge.",
        "The central body holds the largest volume, with smooth surfaces and crisp transitions between planes.",
        "The base is wide and stable, resting flat with a small lip along the bottom.",
        "Small details sit close to the main mass and never break the outer outline.",
        "The object is centred and fills most of the frame height, with even empty margins on both sides.",
        "The whole subject is visible with a clear margin on every side and nothing cut off.",
        "The background is transparent.",
        f"The surfaces use {colors}, with a light from the upper left and softer shadow in the lower right.",
        "A dark outline surrounds the object, and simple two-tone shading gives each face a clear, solid volume.",
    ]


def generate_offline_caption(
    prompt: str,
    palette_colors: list[str] | None = None,
    seed: int = 0,
) -> str:
    """Generate a 120-200 word RD Flow caption from a short request, fully offline."""
    words = prompt.strip().split()
    if len(words) >= 30:
        return _FORBIDDEN.sub("", prompt.strip()).strip()

    rng = random.Random(seed)
    clean = re.sub(r"[^a-zA-Z0-9 ]+", " ", prompt).strip().lower()
    subject = clean or "object"
    subject_words = set(subject.split())
    colors = _palette_phrase(palette_colors)

    if any(k in subject_words for k in QUADRUPED_KEYWORDS):
        sentences = _quadruped_caption(subject, colors, rng)
    elif any(k in subject_words for k in WINGED_KEYWORDS):
        sentences = _winged_caption(subject, colors, rng)
    elif any(k in subject_words for k in BLOB_KEYWORDS):
        sentences = _blob_caption(subject, colors, rng)
    elif any(k in subject_words for k in CREATURE_KEYWORDS):
        sentences = _creature_caption(subject, colors, rng)
    elif any(k in subject_words for k in CONTAINER_KEYWORDS):
        sentences = _container_caption(subject, colors, rng)
    elif any(k in subject_words for k in WEAPON_KEYWORDS):
        sentences = _weapon_caption(subject, colors, rng)
    elif any(k in subject_words for k in BUILDING_KEYWORDS):
        sentences = _building_caption(subject, colors, rng)
    else:
        sentences = _item_caption(subject, colors, rng)

    return _ensure_side_view(_fit_word_count(sentences, rng), prompt)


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
                        return _ensure_side_view(cleaned, prompt)
        except Exception:
            # Fall back silently to offline generator
            pass

    return generate_offline_caption(prompt, palette, seed=seed)
