<!-- skills/sprite-review/SKILL.md -->
---
name: sprite-review
description: Use when reviewing any generated sprite, effect, or imported asset in SpriteFXGen before approval. Builds review artifacts, applies the visual rubric, optionally triages with a local VLM, and records a structured verdict. Human approval is always final.
---

# Sprite review

## Artifacts (auto-built by imaging/contactsheet.py)
`contact_1x.png`, `contact_3x.png` (nearest-neighbor), `preview.gif`. Review at **1×
first** — that's the game's truth — then 3× for detail. Animations: watch the GIF, then
step consecutive frames; motion bugs hide in sampled contact sheets.

## Rubric (check every item)
1. **Silhouette** readable at 1× with a clear focal point; no speckle noise.
2. **Palette:** every color belongs to the master palette (assert programmatically too).
3. **Canvas & anchor:** matches manifest size; feet/anchor pixel where declared.
4. **Animation:** no foot-sliding, no teleporting limbs, weight in wind-up/recovery.
5. **Loops:** seamless. **One-shots:** end empty. No canvas spills.
6. **Style consistency:** outline width, light direction, shading match the style bible.
7. **In-context:** final gate is an in-engine screenshot (headless Godot / Playwright +
   Phaser) at the game's real scale and background.

## Verdict format (stored in `reviews`)
```json
{ "verdict": "pass | fix | reject",
  "issues": [ { "severity": "blocker|major|minor",
                "what": "...", "where": "frame/region", "fix": "concrete action" } ],
  "score": 0 }
```

## Procedure
- Optional VLM triage: POST artifacts to localhost Ollama with this rubric **after the
  generation model has unloaded** (GPU lock). VLM output is triage, never approval.
- On `fix`: address the single worst issue, regen with stored metadata + new seed if
  needed, re-review. On `reject`: write actionable reasons.
- **Human approves.** `sfxg approve` / dashboard button is the only path to `approved`.
- Log every review (reviewer = `vlm` or `human`) — rejected attempts are history, not
  garbage; keep them for comparison.