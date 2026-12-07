"""Tests for vendor-compliant RD Flow caption generation."""

from __future__ import annotations

from spritefxgen.config import DEFAULT_PALETTE
from spritefxgen.providers.captions import generate_offline_caption


def test_caption_shape_and_vendor_rules():
    prompts = [
        "arcane knight",
        "ember fox",
        "storm harpy",
        "moss slime",
        "red health potion",
        "silver longsword",
        "mossy stone tower",
        "wooden treasure chest",
    ]
    forbidden = ("pixel art", "pixelated", "sprite", "64x64", "image", "picture")
    for prompt in prompts:
        caption = generate_offline_caption(prompt, list(DEFAULT_PALETTE), seed=7)
        words = caption.split()
        assert 120 <= len(words) <= 200, (prompt, len(words))
        assert "The background is transparent." in caption
        assert "clear margin on every side and nothing cut off." in caption
        assert "#" not in caption
        lowered = caption.lower()
        assert not any(term in lowered for term in forbidden), prompt


def test_caption_determinism_and_long_prompt_passthrough():
    first = generate_offline_caption("ember fox", list(DEFAULT_PALETTE), seed=42)
    second = generate_offline_caption("ember fox", list(DEFAULT_PALETTE), seed=42)
    assert first == second

    long_prompt = " ".join(["a careful description of a fox"] * 8)
    assert len(long_prompt.split()) >= 30
    caption = generate_offline_caption(long_prompt, list(DEFAULT_PALETTE), seed=1)
    assert caption.startswith("a careful description of a fox")
    assert "sprite" not in caption.lower()
