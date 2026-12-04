<!-- skills/rdflow-captions/SKILL.md -->
---
name: rdflow-captions
description: Use when generating still sprites (characters, items, icons, creatures) with RD Flow 64 in SpriteFXGen. Expands short asset ideas into the 120–200 word captions the model was trained on, enforces palette/transparency/framing rules, and records captions for reproducibility.
---

# RD Flow caption writing

RD Flow 64 draws natively on a 64×64 grid and is **much weaker on short prompts**.
Never send a one-liner. Read `vendor/rd-flow-64`'s prompting guide and use its shipped
caption-writer system prompt (via Ollama, or write the caption yourself in that style).

## Caption template (120–200 words, plain prose, no lists)
1. **Subject** in one sentence.
2. **Each part** with its color and position (head, ears, eyes, body, limbs, accessories).
3. **Pose and view** (e.g., "stands upright, facing forward, full-body front view").
4. **Framing:** centered, fills most of the height, clear margin on every side, nothing
   cut off.
5. **Background:** "The background is transparent." (always for sprites).
6. **Style sentence:** outline color, flat shading + soft highlights, and the palette's
   color words (match the project's master palette).

## Rules
- Pass the master palette to the pipeline (exact kwarg per vendor README) so every pixel
  comes from it; still name the colors in the caption.
- 64×64 is the only output size. Need 32×32? Generate 64, then k-centroid downscale in
  `imaging/normalize.py` — never ask the model for other sizes.
- No text, letters, or logos — the model can't draw them. UI text is done in code.
- Low seed variety: to explore compositions, **reword the caption**, don't just reseed.
- Generate `n=4` per caption; pick visually, not by index.
- Store the final caption verbatim + seed + palette hash in `meta_json` (regen depends
  on it).

## Known limits
Opaque scenes are weaker than transparent sprites (subject gets cropped); unusual
details may be 1–2 px or missing; common subjects only. If a request exceeds these,
route it to the pixelfx/imports providers instead of forcing RD Flow.