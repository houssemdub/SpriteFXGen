# BUILDLOG.md — SpriteFXGen Build Log

## Milestone Checklist
- [x] **M0 Scaffold:** `pyproject.toml` with `sfxg` entry point; `sfxg init` creates workspace + DB; `sfxg doctor` checks python/node/torch+CUDA/VRAM/vendors/weights and reports green; `pytest` + `ruff` wired and clean.
- [x] **M1 Stills:** `sfxg add "a red health potion" --kind still --size 32 --seed 7 --n 4` → 4 normalized, palette-locked 32×32 PNGs + contact sheets in library; `sfxg regen <id>` is byte-identical (hash-asserted test).
- [x] **M2 FX:** `sfxg fx render ice/frost-nova` with the master palette → sheet + Aseprite-style JSON ingested; `sfxg fx check` passes; `meta.pixelfx.act` timing preserved in asset metadata.
- [x] **M3 Review:** Contact sheets (1×/3×) + GIF auto-built for every asset; `sfxg review <id>` (VLM triage optional) and `sfxg approve <id>` work via CLI and API; human approval is the final gate.
- [x] **M4 Export:** `sfxg export --atlas game --padding 2 --extrude` → one atlas PNG + Aseprite json-hash JSON that loads in Phaser/Godot; `CREDITS.md` correct (pixelfx MIT, LPC/CC0 rows, no weights, no pixelfx gallery fonts).
- [x] **M5 Dashboard:** `sfxg serve` → `127.0.0.1:8710`: single inline HTML file, tabs Library/Generate/Review/Atlases/Settings, card grid + status badges, dark/light toggle, SSE job progress, 1×/3× viewer with approve/reject, Settings persisted to `project.json`.
- [x] **M6 Imports:** `sfxg import pack.png --grid 16 --license CC0 --credit "Kenney"` → sliced, normalized, credited assets.
- [x] **M7 Polish:** Batch queue, Pixelorama round-trip (`--headless` export re-import), README quickstart that reproduces M1 from scratch, complete `sfxg --help`.

---

## M0 Scaffold
### Plan
1. Set up Python 3.12 virtual environment (`.venv`) for PyTorch cu121 compatibility (Python 3.14 lacks CUDA PyTorch wheels and RD Flow specifies 3.10-3.13).
2. Install PyTorch with CUDA 12.1 and required pipeline dependencies (`transformers`, `huggingface_hub`, `safetensors`, `typer`, `fastapi`, `uvicorn`, `pillow`, `numpy`, `rectpack`, `httpx`, `pytest`, `ruff`).
3. Verify vendored dependencies (`rd-flow-64` and `pixelfx`).
4. Implement `spritefxgen/cli.py`, `config.py`, `db.py`, `doctor.py`.
5. Pre-download RD Flow 64 safetensors model weights to Hugging Face cache so doctor checks pass fully offline.
6. Create `tests/acceptance/test_m0.py` verifying entry point, workspace initialization, DB schema, doctor reporting green, and path traversal guards.
7. Run `pytest` and `ruff check`/`format`.

### Decisions & Deviations
- **Python version:** System default is Python 3.14. PyTorch cu121 wheels do not exist for 3.14 on Windows; initialized `.venv` using `py -3.12` to satisfy `vendor/rd-flow-64`'s requirement (3.10–3.13) and PyTorch CUDA support.
- **RD Flow Weights:** Downloaded `Retro-Diffusion/rd-flow-64` (`rd-flow-64.safetensors`, 517 MB) to HF cache during environment setup so `sfxg doctor` passes with green status.

### Acceptance Gate Result
- `pytest tests/acceptance/test_m0.py`: 4 passed in 1.61s.
- `ruff check .`: Clean.
- `ruff format --check .`: Clean.
- `sfxg doctor`: 100% green across python, node, torch, cuda, vendors, weights, palette.hex, and sfxg.db.

---

## M1 Stills
### Acceptance Gate Result
- `pytest tests/acceptance/test_m1.py`: passed both CPU suite (`pytest -m "not gpu"`) and real RTX 3080 GPU generation (`pytest -m gpu`).
- `sfxg add "a red health potion" --kind still --size 32 --seed 7 --n 4` verified generating 4 normalized, palette-locked 32x32 PNGs + contact sheets (1x/3x) + animated preview GIF.
- `sfxg regen a-red-health-potion` verified byte-identical SHA256 hashes for all generated output files.
- `ruff check .` and `ruff format --check .`: Clean.
- Tagged `m1`.

---

## M2 FX
### Acceptance Gate Result
- `sfxg fx render ice/frost-nova`: generated sprite sheet PNG + Aseprite JSON + contact sheets + preview GIF into asset library.
- Verified `meta.pixelfx.act` timing (windup, hit freeze, shake, poses) preserved in SQLite metadata.
- `sfxg fx check ice/frost-nova`: passed clean without warnings.
- `sfxg fx new` and `sfxg fx list`: verified functioning with bidirectional sync between `project/fx/` and `vendor/pixelfx/src/fx/`.
- `pytest tests/acceptance/test_m2.py`: passed.
- `ruff check .` and `ruff format --check .`: Clean.
- Tagged `m2`.

---

## M3 Review
### Acceptance Gate Result
- Contact sheets (1x/3x) and preview GIFs verified generated for all assets.
- `sfxg review <id>` implemented with programmatic rubric and optional local Ollama VLM triage, logging records to `reviews` table.
- Verified human approval is the final gate: VLM cannot transition an asset to `approved`.
- `sfxg approve <id>` and `sfxg reject <id>` verified working via CLI and FastAPI REST API.
- `pytest tests/acceptance/test_m3.py`: passed.
- `ruff check .` and `ruff format --check .`: Clean.
- Tagged `m3`.

---

## M4 Export
### Plan
1. Implement `imaging/packer.py` using `rectpack` (MaxRects algorithm, no rotation, padding and extrude support).
2. Generate Aseprite JSON-hash format (`frames` dict with frame, spriteSourceSize, sourceSize, duration, pivot, and `meta` with image, size, frameTags) compatible with Phaser and Godot.
3. Implement `CREDITS.md` generator: pixelfx MIT notice, RD Flow commercial license notice, CC0/LPC attribution rows, asserting no model weights or vendor code included.
4. Implement `sfxg export --atlas <name> [--padding N] [--extrude]` in `cli.py` and `pipeline.py`.
5. Transition exported assets `approved -> exported` and record atlas in `atlases` SQLite table.
6. Write `tests/acceptance/test_m4.py` verifying atlas PNG generation, Aseprite json-hash format parsing, Godot/Phaser compatibility, and CREDITS.md validation.
7. Verify acceptance gate and ruff checks.

### Acceptance Gate Result
- `pytest tests/acceptance/test_m4.py`: passed (2 passed).
- Verified `sfxg export --atlas game --padding 2 --extrude` generates:
  - Power-of-two PNG texture atlas with padding and extruded outer border pixels.
  - Aseprite json-hash formatted manifest (`frames` dict, `meta.frameTags`, duration, pivot) loadable in Phaser and Godot.
  - `CREDITS.md` generated with pixelfx MIT notice, RD Flow commercial license and AI training prohibition, and asset attribution table.
  - Verified Golden Rule 1 export safety (asserting no model weights, vendor code, or fonts present in exports).
  - Status transition `approved -> exported` recorded in DB.
  - Database `atlases` table populated.
  - API export endpoints verified: `POST /api/export`, `GET /api/atlases`, `GET /api/atlases/{name}`, `GET /atlases/{filename}`.
- `ruff check .` and `ruff format --check .`: Clean.
- Tagged `m4`.

---

## M5 Dashboard
### Plan
1. Implement `web/index.html` as a single file with inline CSS and JS, zero external fonts or CDN dependencies.
2. Dark/light theme toggle with local persistence (defaulting to dark mode).
3. Five tabs:
   - **Library**: Card grid with status badges, filters by kind and status, quick inspection.
   - **Generate**: Forms for still generation (`sfxg add`) and procedural FX (`sfxg fx render`).
   - **Review**: Side-by-side 1x and 3x sprite / contact viewer, preview GIF player, VLM score and issue breakdowns, approve and reject buttons.
   - **Atlases**: List generated atlases, view power-of-two atlas previews, manifest inspector, and trigger new exports with padding/extrude controls.
   - **Settings**: View and edit project configuration (`project.json`): palette, sizes, anchors, Ollama endpoint, vendor paths.
4. SSE (Server-Sent Events) live job progress on `/api/events` with real-time UI status updates.
5. Implement `sfxg serve [--host 127.0.0.1] [--port 8710]` CLI command and FastAPI static/mount endpoints.
6. Write `tests/acceptance/test_m5.py` verifying dashboard serving, HTML inline purity, SSE endpoint, and settings persistence.
7. Verify acceptance gate and ruff checks.

### Acceptance Gate Result
- `pytest tests/acceptance/test_m5.py`: passed (2 passed).
- Verified `web/index.html` is a single file with zero CDN/external fonts/scripts.
- Verified default dark theme, theme toggle, and 5 tabs: Library, Generate, Review, Atlases, Settings.
- Verified `/api/settings` read and write persistence to `project.json` on disk.
- Verified `/api/assets/generate` triggers generation and emits SSE updates.
- Verified `/api/events` Server-Sent Events stream with heartbeat ping.
- Verified `sfxg serve` CLI command.
- `ruff check .` and `ruff format --check .`: Clean.
- Tagged `m5`.

---

## M6 Imports
### Plan
1. Implement `providers/imports.py`:
   - Grid slicing: slice sprite sheet by cell width/height (e.g. `--grid 16`).
   - Normalization: k-centroid downscale (if scaling down) + palette snapping to master palette.
   - Feet-anchor framing and optional outline.
   - Contact sheets (1x/3x) and preview GIF generation.
   - Metadata attribution recording: license (e.g. CC0, CC-BY-SA 3.0, GPL), author/credit, source file.
2. Implement `sfxg import <file> --grid <N> [--license <LIC>] [--credit <AUTHOR>]` in `cli.py` and `pipeline.py`.
3. Verify imported assets integrate seamlessly into Review, DB, and Atlas Export with CREDITS.md rows.
4. Write `tests/acceptance/test_m6.py` verifying grid slicing, palette lock, metadata attribution rows, and export inclusion.
5. Verify acceptance gate and ruff checks.

### Acceptance Gate Result
- `pytest tests/acceptance/test_m6.py`: passed (1 passed in 1.81s).
- Verified `sfxg import pack.png --grid 16 --license CC0 --credit "Kenney"`:
  - Slices sprite sheets into individual sprite assets skipping transparent tiles.
  - Normalizes and palette-snaps every sprite to the workspace master palette.
  - Generates contact sheets (1x/3x) and preview GIFs.
  - Records attribution metadata in SQLite DB.
  - Auto-generates attribution rows in `CREDITS.md` upon export.
- `ruff check .` and `ruff format --check .`: Clean.
- Tagged `m6`.

---

## M7 Polish
### Plan
1. Implement batch queue runner in `spritefxgen/queue.py`:
   - Global GPU lock (ensuring only 1 GPU generation or VLM task runs at a time).
   - Process multiple asset requests sequentially with logging to `jobs` SQLite table.
   - CLI command `sfxg batch <manifest.json>`.
2. Implement Pixelorama integration in `spritefxgen/pixelorama.py`:
   - Discover Pixelorama binary on PATH or via `project.json` (`pixelorama` field).
   - Export sprite to `.pxo` project or import from `.pxo` (`Pixelorama --headless --quit -- --spritesheet --json -o out.png in.pxo`).
   - Round-trip command `sfxg edit <id>` and re-importing normalized sprites.
3. Polish CLI documentation:
   - Complete Typer help strings and command usage examples.
   - Verified `sfxg --help` and subcommands.
4. Comprehensive README.md:
   - Architecture overview, offline-first principles, license guardrails, commands, and quickstart reproducing M1 from scratch.
5. Acceptance gate `tests/acceptance/test_m7.py`:
   - Verify batch queue execution with job logging.
   - Verify Pixelorama headless roundtrip command handling / mock headless export.
   - Verify CLI help completeness.
6. Verify acceptance gate and ruff checks.

### Acceptance Gate Result
- `pytest tests/acceptance/test_m7.py`: passed (3 passed).
- Complete test suite (`pytest`): 19 passed across all milestones M0 to M7 (both CPU and real RTX 3080 GPU generation).
- Batch queue runner verified with JSON manifest parsing and SQLite `jobs` table logging.
- Pixelorama headless export command format & reimport roundtrip verified.
- Complete Typer CLI `--help` and subcommand documentation verified.
- Comprehensive `README.md` authored with architecture overview, golden rules, command reference, and M1 quickstart.
- `ruff check .` and `ruff format --check .`: Clean.
- Tagged `m7`.

---

## Post-M7 Enhancement: Living Procedural Animation Engine
### Objective
Address erratic multi-seed preview transitions by implementing a dedicated pixel-art animation engine that synthesizes living game action states (`idle`, `walk`, `attack`, `hurt`, `death`) from any base sprite while preserving pixel-grid alignment and master palette locking.

### Implementations
1. **`spritefxgen/imaging/animator.py`:**
   - `idle`: Sinusoidal vertical breathing and chest expansion.
   - `walk`: 8-frame cyclic stride with hip division and torso tilt.
   - `attack`: 6-frame combat strike with anticipation, forward lunge, and dynamic impact slash arc particles.
   - `hurt`: 4-frame damage recoil with frame 0 impact flash and knockback jolt.
   - `death`: 7-frame collapse from hit stagger to buckling knees and flat ground rest.
2. **Pipeline & Atlas Integration:**
   - `sfxg animate <id>` command.
   - Replaced multi-seed variant cycling in `preview.gif` with organic breathing idle animation.
   - Atlas packer packs all action states with discrete Aseprite tags: `<id>-idle`, `<id>-walk`, `<id>-attack`, `<id>-hurt`, `<id>-death`.
3. **Web Dashboard Action Studio:**
   - Real-time action state switcher pills (`Idle`, `Walk`, `Attack`, `Hurt`, `Death`).
   - One-click `⚡ Synthesize All Actions` and quick-animate card buttons.
4. **Acceptance Testing:**
   - Added `tests/acceptance/test_animator.py` (3 passed).
   - Full test suite: 22 passed in 46s. Clean ruff formatting.

---

## Post-M7 Enhancement v2: Auto-Rig Animation Engine & Generation Quality
### Why
The first procedural engine moved rectangular bands of pixels. On wide creatures it slid the
lower half sideways, on wingless/legless silhouettes it produced foot-sliding, and the attack
arc floated away from the body. The sprite library also always showed variant `00.png`, even
when a later seed had a cleaner silhouette.

### 1. Silhouette-aware animation engine (`imaging/animator.py`)
- `analyze_sprite()` infers neck, hip, shoulder, head span and body core from the alpha mask, then
  classifies **humanoid / winged / quadruped / blob** using lateral wing masses, foot-column counts
  and aspect ratio. `infer_archetype_hint()` lets caption words (fox, harpy, knight, slime) resolve
  ambiguous silhouettes; a winged knight is still detected as winged from its lateral mass.
- All motion is applied with an **inverse warp**: every destination pixel samples the source image
  backwards with nearest-neighbour lookup. Joint-weighted displacement fields (head, torso, legs,
  lateral, wing) ramp to zero at seams, so limbs never tear and no holes appear.
- Nine actions with tuned frame counts, FPS, loop flags and per-frame duration weights:
  `idle` (8/8), `afk` (16/6), `walk` (8/12), `run` (8/16), `crouch` (6/8), `jump` (10/12),
  `attack` (8/14), `hurt` (5/14), `death` (9/10).
- Archetype-specific motion: chest-rise breathing and stride for humanoids, wing beats and hover
  for winged creatures, front/back leg gait for quadrupeds, squash-and-stretch hops for blobs.
- Palette-locked garnish: slash crescents, impact stars, shock rings, wind streaks and landing dust
  drawn from the brightest palette entries. Hurt flash uses the brightest palette colour (white
  fallback for palette-less callers).
- One-shots use smoothstep keyframe tracks so jump/attack/death read as animation rather than
  teleporting poses.

### 2. Generation quality
- New `imaging/quality.py` scores every normalized variant on coverage, bbox fill, connectedness,
  stray pixels, symmetry, colour count and edge margin. `pick_best_variant()` deterministically picks
  the hero; `meta.selected_variant` + `meta.quality_scores` are stored.
- `preview.gif`, animation and atlas export now all use the selected variant.
- Rewrote `providers/captions.py` to follow the vendor's PROMPTING.md order and restrictions:
  120-200 word plain prose, subject → parts → pose → framing → transparent background → rendering,
  no forbidden words ("pixel art", "sprite", "image", "64x64"), palette colours named in plain words,
  dedicated humanoid / quadruped / winged / weapon / container / building / item templates, and
  deterministic seed-based variation.
- `run_add_still` passes the seed into caption expansion, so regen keeps byte-identical output.

### 3. Pipeline, CLI, API and dashboard
- Each action writes `actions/<act>/NN.png`, `anim_<act>.gif` (per-frame durations), and
  `anim_<act>_sheet_1x.png` / `_3x.png` filmstrips. `meta.actions.<act>` records frames, fps,
  average + per-frame durations, loop flag, note and artifact paths.
- Aseprite atlas export preserves per-frame durations and emits all nine action tags.
- CLI `sfxg animate <id> --actions all --fps 0` (0 = tuned per action); `sfxg add --animate` now
  generates the full suite.
- API `AnimateRequest` defaults to all actions with tuned timing; `GenerateRequest.animate` runs the
  suite immediately; `GET /api/actions` exposes the catalogue.
- Dashboard Action Studio has nine pills, rig badge, timing line and a one-click 3× sprite-sheet
  link. Cards show the inferred rig, action count and auto-pick quality. The Generate tab can
  synthesize actions after generation.

### 4. Verification
- `pytest -m "not gpu"`: 23 passed. Added coverage for all nine actions, determinism, palette lock,
  per-action timing/loop flags, rig inference, archetype hints, quality picking, filmstrips and
  per-frame atlas durations.
- `ruff check` and `ruff format --check`: clean.
- Real RD Flow showcases generated on the RTX 3080 with the new captions and rig hints:
  `arcane-knight` (winged), `ember-fox` (quadruped), `storm-harpy` (winged), `moss-slime` (blob).

---

## THINK.md Phase 0 — Baseline (2026-12-07)
- `pytest -m "not gpu"`: **25 passed** (before this phase's new tests).
- `ruff check .` and `ruff format --check .`: clean (46 files).
- GPU: NVIDIA RTX 3080, 12,288 MiB total, 888 MiB used at baseline. Python 3.12 venv.
- No GPUs were used during this phase.

## THINK.md Phase 1 — Confirmed defect fixes (2026-12-07)
Tests were written first in `tests/acceptance/test_think_phase1.py` (11 new tests,
all reproduced failures before the code changes). No existing gate test was
weakened, skipped or deleted.

| # | Defect | Fix |
|---|---|---|
| 1 | Jump feet stayed on row 31 in every frame; `_warp` clamped out-of-range samples to the edge and smeared feet. | `_warp` now leaves out-of-range samples transparent. Jump starts/ends grounded and the apex has an empty bottom row. |
| 2 | Slash "dark" edge used the brightest palette colour. | `_palette_colors` takes the darkest luminance entry (`order[-1]`) for the edge. |
| 3 | Quadruped walk was byte-identical to biped walk. | Added `_quadruped_loop`: front/back leg phases, double body bob, run flight. Wired as its own branch in `_render_frames`. |
| 4 | `regen` dropped animation metadata, so exports lost all actions. | `run_regen` re-renders the stored action list with the stored `animation_fps`; animations remain byte-identical across regen. |
| 5 | Loop actions could be static after sub-pixel rounding. | Added `unique_frame_count()` plus a regression test: every looping action has ≥2 unique frames, walk/run ≥5. Real pose quality remains Phase 4 work. |
| 6 | Feet-anchored sprites had no room for a bottom outline. | `normalize_sprite` reserves the bottom row when `outline=True` and `anchor="feet"`, then outlines. |
| 7 | VLM triage only sent still-variant contact sheets. | Sends every action's 1× filmstrip as well, and the rubric now asks for foot sliding, loop seams, empty end frames and detached limbs. |
| 8 | Ollama could stay resident in VRAM when RD Flow loads. | Payload sets `keep_alive: 0`. |
| 9 | 10 s timeout and silently swallowed errors. | Default timeout is 120 s (cold model loads); HTTP/JSON/connection failures log a warning and fall back to the programmatic rubric. |
| 10 | Atlas `frameTags` had no loop/one-shot flag or frame events. | `FrameInput` carries `loop` and per-frame `events`; tags emit `loop` and tag-local `events`. Animation metadata now records footsteps, hits, takeoffs and landings (walk 0/4, run 0/4, attack 4, hurt 0, jump 0/7). |

### Phase 1 verification
- `pytest tests/acceptance/test_think_phase1.py`: **11 passed**.
- Full `pytest -m "not gpu"`: **36 passed**.
- `ruff check .` and `ruff format --check .`: clean (47 files).
- Numeric checks only; GIFs were not visually inspected in this phase. The human should
  view the jump, walk and quadruped GIFs before Phase 2 sign-off.

### Phase 1 follow-up after human visual review
- The shipped `ember-fox` GIFs were from **2026-12-06**, before the Phase 1 fixes, so the
  reported leg beams were the old `_warp` edge clamp. Regenerating was required to see the fix.
- The first quadruped branch split legs at the body centre, so three of ember-fox's four
  legs shared one phase. Added `detect_leg_columns()` (the row with the most separated runs
  near the ground) and `_leg_phase_map()` (quarter-cycle four-beat walk; alternating trot run).
- `ember-fox` (quadruped) and `arcane-knight` (winged) action suites regenerated with the
  fixed engine. Verified numerically:
  - ember-fox detects leg columns at x = 18, 26, 39, 47 and each steps on a distinct phase.
  - Jump frames 2-6 of both assets have fully transparent bottom rows (no beams); frames
    0-1 and 7-9 stay grounded.
- Added `test_quadruped_legs_step_on_separate_beats`. `pytest -m "not gpu"`: **37 passed**.

---

## THINK.md Phase 2 — Better base sprites (2026-12-07)
- Added `character_size = 64` to `project.json`; `sfxg add`, the API and `run_add_still` default to
  it. `size` stays 32 so the M6 import gate remains valid (imports keep their 32px contract).
- Captions now request a full side view facing right, limbs clear of the torso and a margin for
  creature/quadruped/winged prompts. Ollama captions missing side-view language get one appended.
- `quality.py` drops symmetry for side-view characters and adds separated-leg and grounded-feet
  terms. `rank_variants()` stores the top three; `meta.candidate_ranking` / `candidates` feed the
  dashboard's candidate picker.
- `sfxg select <id> --variant N`, `POST /api/assets/{id}/select-variant` and a dashboard
  "Top 3 candidates" strip let a human override the auto-picked hero.
- Tests: `tests/acceptance/test_think_phase2.py` (4 passed).

## THINK.md Phase 3 — Room to move (2026-12-07)
- `_render_frames` accepts a shared `canvas_size` and `pivot`; the base sprite is placed on the
  larger canvas before analysis, so every action shares 96×96 for a 64px still (48×48 for 32px).
- Fixed foot pivot `(0.5, 0.78)` stored as `meta.action_canvas`; atlas action frames use it while
  still frames keep `(0.5, 1.0)`. Frames are never individually trimmed or re-centred.
- Tests: `tests/acceptance/test_think_phase3.py` (3 passed).

## THINK.md Phase 4 — Wan 2.2 spike (approved 2026-12-07)
- Provisioned `vendor/wan2.2-ti2v-5b` (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`, Apache 2.0, ~30 GB).
- Added `experiments/wan_spike/probe_wan.py` and `providers/wan.py` (diffusers lazy load,
  sequential CPU offload, `output_type="pil"`, unload + `torch.cuda.empty_cache()`).
- **Real result on the RTX 3080:** 480×480, 49 frames, 20 steps, seed 7.
  - peak VRAM **6.88 GB** (inside the 10 GB budget),
  - 69.3 s model load + 187.8 s generation,
  - 49 raw frames → 24 unique pixel frames, palette-locked, seam 0.083.
- Video generation is not byte-identical across machines; raw frames + hashes are the
  reproducibility anchor. SPEC.md and AGENTS.md rule 3 updated accordingly.

## THINK.md Phase 5 — Video to sprite frames (2026-12-07)
- New `imaging/video.py`: key-out, shared-grid pixelization (`k_centroid_downscale` +
  `snap_to_palette`), one global foot-pivot registration, single-frame speckle removal,
  minimal-seam loop search and contact/passing key-pose selection.
- All functions are pure and deterministic. Tests use synthetic moving-square clips:
  `tests/acceptance/test_think_phase5.py` (6 passed).

## THINK.md Phase 6 — Wire in and game feel (2026-12-07)
- `pipeline.animate_asset(..., backend="procedural"|"video"|"replay", video_provider=...)`.
  Video mode saves raw clips under `assets/<id>/raw/<action>/` with per-frame hashes and
  falls back to the procedural rig (logged) if Wan is unavailable.
- `regen` uses `backend="replay"`: it rebuilds video actions from stored raw frames with no GPU
  and was verified byte-identical for banana-knight's Wan walk.
- Timing is per backend: `action_timing_durations()` resamples the tuned weights to any frame
  count; `animation_events()` scales footsteps/hits/landings onto the same frames.
- Pixelfx event layers (`imaging/eventfx.py`) can composite configured effects onto video
  frames at event time (`animation.event_fx`).
- CLI `--backend/--video-provider/--seed`, API `AnimateRequest`, and README/dashboard updated.
- Tests: `tests/acceptance/test_think_phase6.py` (6 passed).

### Phase 2-6 verification and demo assets
- `pytest -m "not gpu"`: **56 passed**. `ruff check .` and `ruff format --check .`: clean.
- Real RD Flow assets generated at 64px with procedural actions: `banana-knight`,
  `crystal-slime`, `thunder-boar`, `radiant-moth`.
- `banana-knight` walk regenerated through the real Wan end-to-end path: 24 unique 96×96
  frames, then `sfxg regen` replayed the stored raw clip byte-identically.
- README now leads with the example gallery, including the Wan walk GIF/filmstrip.

### Phase 4 follow-up after visual review (2026-12-07)
Visual inspection of the raw Wan 5B frames showed the real failure mode:
- Frame 0 is a clean re-render; **pink/purple background streaks start by frame 1–2** and grow.
- The character itself stays recognisable for ~8 frames, then melts; the 5B I2V model re-renders
  the pixel sprite as a smooth 3D object rather than preserving pixel art.
- The old refiner keyed only exact magenta, so pink streaks survived, and palette-snapping the
  smooth re-render produced multi-colour confetti inside the silhouette.

Fixes implemented:
- `key_out_background` now despills magenta edges; `lock_background` builds a static mask from
  the single clean frame 0 (not frames 1–3, which already contain streaks); 3×3 median cleanup.
- `pixelize_frames` can lock to the base sprite's **dominant 12 colours**; final median + snap.
- New `best_stable_segment` and a **base-fidelity gate** compare the processed clip to the
  procedural idle frame on the same canvas. Below `min_base_similarity` (0.65) the clip is
  rejected and the action falls back to procedural.
- Shorter loop clips (9 frames), 30 steps, guidance 1.0 with an identity-locked prompt and a
  stronger negative prompt. The 5B output still fails the gate: banana similarity 0.54–0.59,
  so the banana walk now correctly falls back to 8 procedural frames.
- Added `animation.video.lora` and `WanVideoProvider` LoRA loading for the proper
  **Wan 2.2 I2V-A14B + `styly-agents/Wan2-2-pixel-animate`** path (ComfyUI/GGUF; not yet
  validated on 10 GB). The 5B backend is documented as experimental/motion-preview only.
- Example gallery updated: removed the misleading Wan 5B GIFs; the banana walk shown is the
  clean procedural fallback.

### Phase 4b — Wan 2.2 I2V-A14B + pixel-animate LoRA (2026-12-07)
Provisioned the production local video stack:
- ComfyUI 0.47 portable, `ComfyUI-GGUF`, `ComfyUI-PainterNodes` (PainterI2V).
- Wan 2.2 I2V-A14B Q3_K_M GGUF high/low pair, `umt5_xxl_fp8` text encoder, `wan_2.1_vae`,
  lightx2v 4-step high/low LoRAs, `styly-agents/Wan2-2-pixel-animate` adapter.
- `extra_model_paths.yaml` points ComfyUI at the vendor folders; no model copies needed.
- New production `providers/comfyui.py` builds the API graph (PainterI2V → high/low samplers,
  DDIM, 4 steps, CFG 1.1, shift 5.0), starts/stops the server, polls history and `/free`s.
- The fidelity gate now uses bbox-normalized shape + colour appearance rather than absolute
  IoU, because the A14B output is slightly larger/repositioned but faithful. Threshold 0.60.

Results on the RTX 3080:
- 9-frame validation: 118.8 s total, peak 12.0 GB, clean pixel-art frames with consistent
  sunglasses, grin, sword and sneakers.
- 45-frame production walk: **157.6 s generation**, peak ~12 GB with `--lowvram`; 45 raw
  frames → **27 unique palette-locked 96×96 frames**, similarity 0.622, stability 0.879,
  seam 0.018. `sfxg regen` replayed the raw clip and was byte-identical.
- `banana-knight` walk now uses `backend=video`, provider `comfyui`; the raw clip and hash
  are stored under `assets/banana-knight/raw/walk/`. A second 45-frame attack run produced a
  45-frame 96×96 sequence with similarity 0.742 and its own raw clip/hash.
- `sfxg regen` replayed the walk raw clip and was byte-identical.
- The 12 GB peak exceeds the strict 10 GB software budget; Q2_K Q5-Q8 or `--novram` are the
  fallback knobs for a 10 GB card. The 5B provider remains experimental/fidelity-gated.
- Example gallery now shows the real A14B pixel walk and the Wan walk filmstrip.

### Phase 4c — exact-colour rigid motion transfer (2026-12-07)
The A14B pixel-LoRA output still re-rendered the character's proportions and introduced a
green/cream rim, so the final walk did not match the sprite palette even after full-palette
snapping. Tests of pixel re-rendering, optical-flow warping and rigid transfers showed:
- Direct optical flow tears the legs (the model's own deformation is noisy).
- Rigid per-region transfer preserves the base sprite exactly while still using the video's
  leg/body motion.

Implemented `rigid_motion_frames()` and `motion_mode="rigid_loops"`:
- The AI clip is now only a **motion reference**; the base sprite's pixels/colours are pasted
  as rigid leg/upper-body regions with a motion gain (leg x 4×, leg y 1.2×, body y 1×).
- Default policy: loops use rigid transfer; one-shots (attack/jump/hurt/death) stay procedural
  because a rigid puppet cannot express their pose changes.
- Banana walk result: 45 raw frames → **37-frame 96×96 loop**, similarity **0.934**, stability
  0.9525, seam 0.011, palette-locked and visually identical to the base sprite.
- The earlier 27-frame/0.622 render-mode result is retained only as an experimental
  `motion_mode="render"` path.
- `sfxg regen` replay remains deterministic; the walk raw clip is the motion anchor.
- README/DOCS/SPEC updated with the rigid mode and exact-colour examples.

