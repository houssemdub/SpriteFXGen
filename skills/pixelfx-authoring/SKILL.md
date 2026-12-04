<!-- skills/pixelfx-authoring/SKILL.md -->
---
name: pixelfx-authoring
description: Use when creating, editing, or rendering VFX effects (fire, explosions, magic, hits, projectiles, weather, UI juice) via the vendored pixelfx repo in SpriteFXGen. Covers the draft→render→look→check→refine loop, palette ramps, and the ingestion gate.
---

# pixelfx effect authoring

**First read the authoritative sources:** `vendor/pixelfx/docs/AUTHORING.md` and
`vendor/pixelfx/skills/pixelfx`. This skill only adds SpriteFXGen integration rules.

## Integration rules
- Author effects in `project/fx/<category>/<name>.js`; sync into
  `vendor/pixelfx/src/fx/` before running tools; sync back after edits. Vendor stays
  otherwise pristine.
- Map the project's master palette to a dark→bright ramp and pass it via
  `--opts '{"palette": [...]}'`; effects must honor `o.palette` and `o.seed`.
- All commands run with `cwd=vendor/pixelfx`, subprocess list args.

## The loop (minimum 3 rounds for new effects)
```bash
node tools/new.mjs arcane/my-spell        # add --loop for loops
node tools/render.mjs arcane/my-spell --zoom 3   # records/<id>/contact.png — LOOK at it
node tools/render.mjs arcane/my-spell --gif      # motion check
node tools/check.mjs arcane/my-spell             # must pass clean
node tools/act.mjs arcane/my-spell               # if it has a character: consecutive steps
```
Fix the **worst** thing each round, re-render, look again. `check` catches spills,
seams, unseeded randomness, empty-end violations, >2 ms frames — it is the gate, not
a suggestion. An effect never leaves `generating` until `check` passes.

## Quality bar (condensed — full bar in AUTHORING.md)
- 1 px lines, rims, trails + additive light; never big flat saturated fills.
- Smoke/vapour are translucent volumes, never dithered checkerboards.
- Choreography: anticipation → release (1–2 white-hot frames) → spread → decay.
- One-shots draw **nothing at t = duration**; loops are seamless. Seeded `Rng` only.
- Reads at 1× with a clear focal point. Original designs — techniques, not copies.
- Character effects export `act` (wind-up, hit-freeze, recovery); preserve it.

## Ingestion
`--sheet` output (PNG + Aseprite-style JSON) is ingested into the library with
`meta.pixelfx` intact — especially `act` timing, which the game uses for hit-stop and
shake. Store effect source + palette + seed in `meta_json` for regen.