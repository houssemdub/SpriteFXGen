# SpriteFXGen — Complete Technical Documentation

SpriteFXGen is a local-first sprite generation, procedural visual effects, and texture atlas pipeline. It unifies AI diffusion models, procedural animation scripting, asset normalization, review triage, and atlas packing into a cohesive offline system.

---

## Table of Contents

1. [Architecture & Pipeline Overview](#1-architecture--pipeline-overview)
2. [Workspace & Directory Map](#2-workspace--directory-map)
3. [State Machine](#3-state-machine)
4. [CLI Command Reference](#4-cli-command-reference)
5. [Web Dashboard Guide](#5-web-dashboard-guide)
6. [REST API & SSE Reference](#6-rest-api--sse-reference)
7. [Provider Subsystems](#7-provider-subsystems)
8. [Imaging & Normalization Pipeline](#8-imaging--normalization-pipeline)
9. [Atlas Packing & Extrusion](#9-atlas-packing--extrusion)
10. [Video Animation Backend (Wan 2.2)](#video-animation-backend-wan-22)
11. [Review & Visual Triage Subsystem](#10-review--visual-triage-subsystem)
11. [Attribution & License Guardrails](#11-attribution--license-guardrails)
12. [Game Engine Integration](#12-game-engine-integration)
13. [Configuration Reference](#13-configuration-reference)

---

## 1. Architecture & Pipeline Overview

SpriteFXGen follows an asset-first pipeline designed to convert raw text descriptions, procedural code, or third-party packs into game-ready sprites:

$$\text{Spec} \longrightarrow \text{Generate} \longrightarrow \text{Normalize} \longrightarrow \text{Review} \longrightarrow \text{Approve} \longrightarrow \text{Export}$$

### Core Tenets
- **Local-First & $0 Cost:** All generation, rendering, downscaling, packing, and serving occurs strictly on the local machine without remote dependencies or telemetry.
- **Seeded Reproducibility:** Every generated still sprite and procedural effect is deterministically keyed by a random seed, palette hash, and parameter set. `sfxg regen <id>` produces byte-identical files.
- **Strict License Guardrails:** Generated game exports bundle only texture images and auto-generated `CREDITS.md`. AI model weights, vendor code, and proprietary fonts are strictly isolated and never bundled.
- **GPU Discipline:** Single-GPU job lock (`asyncio.Lock`). Diffusion pipelines unload from VRAM before vision triage runs, operating strictly within a 10 GB VRAM envelope.

---

## 2. Workspace & Directory Map

A standard SpriteFXGen project workspace resides in `./project` (or the directory indicated by `--workspace` / `SFXG_WORKSPACE`):

```
project/
├── project.json       # Project configuration (palette, canvas size, anchor, FPS)
├── palette.hex        # Active master palette (hex color list, one per line)
├── sfxg.db            # SQLite database (assets, jobs, palettes, reviews, atlases)
├── CREDITS.md         # Auto-generated license and attribution manifest
├── assets/            # Ingested asset library
│   └── <asset-id>/
│       ├── 00.png           # Primary normalized sprite (32x32 etc.)
│       ├── 01.png           # Variant 1 (if n > 1)
│       ├── contact_1x.png   # 1x actual size contact sheet
│       ├── contact_3x.png   # 3x scaled nearest-neighbor sheet
│       └── preview.gif      # Animated preview GIF
├── fx/                # Authored procedural PixelFX scripts (<category>/<name>.js)
└── atlases/           # Exported game atlases
    ├── <atlas>.png    # Power-of-two packed texture atlas
    ├── <atlas>.json   # Aseprite JSON-hash animation manifest
    └── CREDITS.md     # Packaged credits copy for game distribution
```

---

## 3. State Machine

Asset states are strictly enforced in `spritefxgen/pipeline.py`. Illegal transitions raise `StateTransitionError`.

```
                    ┌──────────────┐
                    │    draft     │
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
             ┌─────►│  generating  │
             │      └──────┬───────┘
             │             │
             │             ▼
             │      ┌──────────────┐
             │      │ normalizing  │
             │      └──────┬───────┘
             │             │
             │             ▼
             │      ┌──────────────┐
             ├─────►│    review    │◄────┐
             │      └──┬────────┬──┘     │
             │         │        │        │
             │         ▼        ▼        │
             │  ┌──────────┐ ┌─────────┐ │
             │  │ approved │ │rejected │ │
             │  └─────┬────┘ └─────────┘ │
             │        │                  │
             │        ▼                  │
             │  ┌──────────┐             │
             └──┤ exported │─────────────┘
                └──────────┘
```

- **draft:** Initial manifest record prior to generation.
- **generating:** Provider is producing raw RGBA outputs (RD Flow diffusion or PixelFX node execution).
- **normalizing:** Scaling, palette snapping, anchor positioning, and contact sheet generation.
- **review:** Asset is ready for visual inspection. Automated VLM triage records pass/fix/reject verdicts.
- **approved:** Human gatekeeper has approved the asset. Eligible for atlas export.
- **rejected:** Asset failed human standards or was rejected during review.
- **exported:** Asset has been packed into one or more game texture atlases.

---

## 4. CLI Command Reference

All commands are accessed via `sfxg [OPTIONS] COMMAND [ARGS]`.

### Global Options
- `-w, --workspace <path>`: Override the workspace root (defaults to `./project` or `$SFXG_WORKSPACE`).
- `--help`: Display available commands and options.

---

### `sfxg init`
Initialize a new project workspace, palette, and database.
```bash
sfxg init [--name <PROJECT_NAME>]
```
- `--name`: Project title stored in `project.json` (default: `"SpriteFXGen Game"`).

---

### `sfxg doctor`
Run diagnostic tests across system environment, runtime dependencies, GPU, vendors, and weights.
```bash
sfxg doctor [--json]
```
- `--json`: Emit machine-readable JSON status report.

---

### `sfxg status`
List all ingested assets, their IDs, kinds, states, dimensions, and names.
```bash
sfxg status
```

---

### `sfxg add`
Generate, normalize, and ingest a new still sprite into the library.
```bash
sfxg add <PROMPT> [OPTIONS]
```
- `<PROMPT>`: Natural language description of the sprite (e.g. `"golden chalice"`).
- `--id <ID>`: Explicit kebab-case asset identifier (auto-slugged if omitted).
- `--kind <still|tile>`: Asset kind (default: `still`).
- `--size <INT>`: Target canvas dimension in pixels (default: `32`).
- `--anchor <feet|center|top>`: Framing anchor on canvas (default: `feet`).
- `--seed <INT>`: Generation seed for deterministic output (default: `7`).
- `--n <INT>`: Number of variants to generate (default: `4`).
- `--provider <fake|rdflow>`: Diffusion provider override (default: configured in `project.json`).
- `--caption <TEXT>`: Explicit 120–200 word caption overriding the automated caption expander.
- `--outline`: Apply a 1px dark contour outline to the sprite.
- `--animate / --no-animate`: Auto-synthesize the full nine-state action suite after generation.

---

### `sfxg animate`
Synthesize smooth procedural pixel-art animations from any base sprite.
```bash
sfxg animate <ASSET_ID> [OPTIONS]
```
- `--actions <idle,afk,walk,run,crouch,jump,attack,hurt,death|all>`: Action states to synthesize (default: `"all"`).
- `--fps <INT>`: Override every action's playback rate; `0` (default) uses each action's tuned timing.

---

### `sfxg regen`
Regenerate an asset byte-for-byte from its recorded SQLite metadata.
```bash
sfxg regen <ASSET_ID>
```

---

### `sfxg review`
Run automated visual rubric evaluation and optional local Ollama vision triage.
```bash
sfxg review <ASSET_ID> [--vlm/--no-vlm]
```
- `--vlm / --no-vlm`: Enable or bypass local multimodal VLM analysis (default: `--vlm`).

---

### `sfxg approve`
Human approval gate. Transitions an asset from `review` to `approved`.
```bash
sfxg approve <ASSET_ID> [--note <COMMENT>]
```

---

### `sfxg reject`
Reject an asset. Transitions state to `rejected`.
```bash
sfxg reject <ASSET_ID> [--reason <REASON>]
```

---

### `sfxg fx` Subcommands
Author, test, and render procedural PixelFX animations.

- **`sfxg fx list [PATTERN]`**: List available effect definitions in the vendor and project catalogs.
- **`sfxg fx new <CATEGORY>/<NAME> [--loop]`**: Scaffold a new effect template in `project/fx/<category>/<name>.js`.
- **`sfxg fx check <CATEGORY>/<NAME>`**: Run automated seam, bounds, and syntax validation on an effect.
- **`sfxg fx render <CATEGORY>/<NAME> [--seed INT]`**: Render the effect with the master palette, slice frames, generate preview artifacts, and ingest into the library.

---

### `sfxg import`
Slice, normalize, and credit external sprite sheets (CC0 packs, LPC assets).
```bash
sfxg import <PATH> [OPTIONS]
```
- `<PATH>`: Path to input PNG sprite sheet.
- `--grid <INT>`: Grid cell size in pixels for slicing (e.g. `16`).
- `--license <TEXT>`: Asset license (e.g. `"CC0"`, `"CC-BY-SA 3.0"`, `"GPL 3.0"`).
- `--credit <TEXT>`: Author or creator attribution (e.g. `"Kenney"`).
- `--size <INT>`: Target canvas dimension (default: configured project size).
- `--anchor <feet|center|top>`: Canvas anchor framing.
- `--prefix <ID>`: Asset ID prefix (defaults to filename stem).

---

### `sfxg export`
Pack approved assets into a power-of-two texture atlas, Aseprite JSON manifest, and `CREDITS.md`.
```bash
sfxg export [OPTIONS]
```
- `--atlas <NAME>`: Atlas filename prefix (default: `"game"`).
- `--padding <INT>`: Spacing between packed sprites in pixels (default: `2`).
- `--extrude`: Duplicate 1px border pixels around sprites to prevent texture filtering seams.

---

### `sfxg batch`
Execute batch sprite generation from a JSON manifest file with SQLite job queue tracking.
```bash
sfxg batch <MANIFEST_JSON> [--provider <fake|rdflow>]
```

---

### `sfxg edit`
Launch Pixelorama for manual editing or reimport an externally edited PNG file.
```bash
sfxg edit <ASSET_ID> [--reimport <PATH>]
```

---

### `sfxg serve`
Run the local web dashboard and REST API server.
```bash
sfxg serve [--host <HOST>] [--port <PORT>]
```
- `--host`: Bind address (default: `127.0.0.1` — Golden Rule 4 mandates localhost).
- `--port`: Listen port (default: `8710`).

---

## 5. Web Dashboard Guide

The web dashboard is served from `http://127.0.0.1:8710`. It is built as a single inline file (`spritefxgen/web/index.html`) with zero external font or CDN dependencies.

### Features
- **Theme Toggle:** Persistent Dark/Light theme selector (default: dark mode).
- **Library Tab:**
  - Card grid displaying animated preview GIFs and nearest-neighbor contact sheets.
  - Filter by asset kind (`still`, `fx`, `anim`, `tile`) and pipeline status (`draft`, `generating`, `review`, `approved`, `exported`, `rejected`).
  - Quick action buttons: **Inspect**, **Approve**, **Reject**.
- **Generate Tab:**
  - Integrated forms for diffusion sprites (RD Flow 64) and procedural VFX (PixelFX).
  - Configurable seed, variants count, anchor framing, and canvas dimensions.
- **Review Tab:**
  - Side-by-side 1× pixel-perfect viewer and 3× nearest-neighbor scaled canvas.
  - Visual rubric evaluation score breakdown (Silhouette, Palette snap, Anchor drift, Animation loop seams).
  - One-click VLM triage via local Ollama.
- **Atlases Tab:**
  - Export controls for atlas name, padding, and extrusion.
  - Manifest inspector and instant PNG/JSON asset download links.
- **Settings Tab:**
  - Visual color swatch editor for the master palette.
  - Live configuration updater for `project.json` (anchors, default sizes, FPS, Ollama URL).
- **Live SSE Indicator:** Real-time connection badge receiving Server-Sent Events from `/api/events` to automatically refresh asset cards without page reloads.

---

## 6. REST API & SSE Reference

The server exposes a standard REST API powered by FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves dashboard single-file HTML. |
| `GET` | `/api/health` | Healthcheck returning `{"status": "ok"}`. |
| `GET` | `/api/assets` | Query assets with optional `?kind=` and `?status=` filters. |
| `GET` | `/api/assets/{id}` | Retrieve individual asset metadata. |
| `POST` | `/api/assets/generate` | Trigger still or VFX generation. |
| `POST` | `/api/assets/{id}/review` | Run visual rubric / VLM triage. |
| `POST` | `/api/assets/{id}/approve` | Human approval gate (`{"note": "..."}`). |
| `POST` | `/api/assets/{id}/reject` | Reject asset (`{"reason": "..."}`). |
| `GET` | `/api/assets/{id}/reviews`| Fetch review history and rubric issues. |
| `GET` | `/api/atlases` | List generated texture atlases. |
| `GET` | `/api/atlases/{name}` | Get details of a specific atlas. |
| `POST` | `/api/export` | Run atlas packing (`{"atlas": "game", "padding": 2, "extrude": true}`). |
| `GET` | `/api/settings` | Read current `project.json`. |
| `POST` | `/api/settings` | Update and persist `project.json`. |
| `GET` | `/api/events` | Server-Sent Events (SSE) live progress stream. |
| `GET` | `/assets/{id}/{file}` | Serve asset artifacts (`preview.gif`, `contact_1x.png`, etc.). |
| `GET` | `/atlases/{file}` | Serve generated atlas images and JSON manifests. |

---

## 7. Provider Subsystems

### 1. RD Flow 64 (`spritefxgen/providers/rdflow.py`)
- Local diffusion model specialized for 64×64 pixel art sprites.
- Weights: `rd-flow-64.safetensors` (517 MB).
- Captions are structured using a 120–200 word descriptive format adhering to the prompt syntax guide (specifying angle, colors from the active palette, materials, and background elimination).
- GPU Discipline: Unloads weights (`del pipe; torch.cuda.empty_cache()`) immediately after batch generation to guarantee VRAM availability for Ollama vision triage.

### 2. PixelFX (`spritefxgen/providers/pixelfx.py`)
- Procedural particle and animation rendering engine executing on Node.js.
- Synchronizes effect code bidirectionally between `project/fx/<category>/<name>.js` and `vendor/pixelfx/src/fx/`.
- Preserves `meta.pixelfx.act` timing metadata (windup, hit freeze, camera shake, and animation key poses).

### 3. Imports (`spritefxgen/providers/imports.py`)
- Ingests external sprite packs and tilesets.
- Uniform grid slicing or automatic bounding box separation.
- Automatic conversion and palette snapping against the master palette.
- Captures attribution metadata (`license`, `credit`, `source`).

### 4. Fake (`spritefxgen/providers/fake.py`)
- Fast, deterministic synthetic image generator for unit testing, acceptance tests, and CPU-only environments (`pytest -m "not gpu"`).

---

## 8. Imaging & Normalization Pipeline

All imaging operations in `spritefxgen/imaging/` are implemented as pure functions using NumPy and Pillow.

### `k-centroid` Downscaling (`normalize.py`)
Unlike standard bilinear or bicubic resampling which blend colors and introduce blur, `k-centroid` downscaling:
1. Partitions the high-resolution source image (e.g. 64×64) into discrete grid cells corresponding to target pixels (e.g. 32×32).
2. Calculates opacity masks per block. Cells with $<50\%$ opaque pixels become transparent.
3. Selects the statistical mode (dominant unique color) of opaque pixels.
4. Snaps the selected RGB value to the nearest neighbor in the active palette using Euclidean distance in RGB color space.

### Canvas Framing & Anchoring (`enforce_anchor`)
- **Feet:** Positions the bottom-most pixel of the sprite bounding box at the bottom edge of the target canvas ($y = \text{target\_h} - \text{crop\_h}$), centered horizontally.
- **Center:** Centers the bounding box both horizontally and vertically.
- **Top:** Positions the top-most pixel at $y = 0$, centered horizontally.

### Outline Enforcement (`apply_outline`)
- Computes 4-way neighbor shifts of the alpha mask to add a solid 1px dark perimeter around sprites.

---

## 9. Procedural Pixel-Art Animation Engine (`animator.py`)

The engine treats a still sprite as a deformable pixel volume. It infers a lightweight rig from the alpha silhouette, classifies the subject, and then *inverse-warps* the original pixels through smooth displacement fields. Every destination pixel samples the source image backwards with nearest-neighbour lookup, so limbs and wings never tear, holes never open, and output stays on the pixel grid. No wall clock or unseeded randomness is used, and every frame is re-snapped to the master palette.

### Auto-rig inference (`analyze_sprite`)
- Locates the silhouette bounding box, then finds the **neck** (narrowest upper row) and **hip** (narrowest lower-middle row).
- Measures head span and torso core width, then categorises the subject as **humanoid**, **winged**, **quadruped**, or **blob**:
  - *Winged:* wide aspect with balanced left/right lateral masses extending over many rows.
  - *Quadruped:* wide aspect or three-plus separate leg columns near the ground.
  - *Humanoid:* tall silhouette with two feet.
  - *Blob:* compact, rounded masses (slimes, bottles, props).
- A subject-word hint (`infer_archetype_hint`) can override the geometric guess from captions such as "fox", "harpy" or "slime"; the resulting archetype is stored in `meta_json`.

### Deformation model
- Smooth weight fields (`head`, `torso`, `legs`, `lateral`, `wing`) ramp to zero at joints, so neighbouring rows cannot separate.
- Motions are authored as displacement equations (bob, sway, lean, stride, lift, flap, squash/stretch) and one-shot keyframe tracks with smoothstep easing.
- Garnish (slash crescents, impact stars, shock rings, wind streaks, landing dust) is drawn with the brightest palette entries, then palette-snapped.
- The palette-aware hurt flash uses the brightest master-palette colour (plain white when no palette is supplied).

### Action catalogue and tuned timing
| Action | Frames | FPS | Loop | Description |
|---|---|---|---|---|
| `idle` | 8 | 8 | yes | Chest rise, gentle bob, head lag, arm drift |
| `afk` | 16 | 6 | yes | Slow relaxed sway and slouch |
| `walk` | 8 | 12 | yes | Alternating stride, contact bobs, arm swing, forward lean |
| `run` | 8 | 16 | yes | Longer stride, bigger bob, airborne passing frames |
| `crouch` | 6 | 8 | yes | Ground-anchored compression with subtle breathing |
| `jump` | 10 | 12 | no | Anticipation, launch stretch, apex, fall, landing squash, recover |
| `attack` | 8 | 14 | no | Anticipation, upper-body lunge, slash/shock/wind effect, recovery |
| `hurt` | 5 | 14 | no | Palette flash, knockback, shake, settle |
| `death` | 9 | 10 | no | Stagger, buckle, shear fall, dust, flat rest |

Winged creatures flap through idle/walk/run and fold their wings when crouching. Quadrupeds use a front/back leg gait. Blobs use squash-and-stretch hops. One-shot actions use per-frame duration weights so anticipation and impact frames hold longer.

### Pipeline artifacts
For every action the pipeline writes:
- `actions/<action>/00.png…` — individual frames
- `anim_<action>.gif` — tuned per-frame GIF at 2× nearest-neighbour
- `anim_<action>_sheet_1x.png` / `_3x.png` — horizontal filmstrip
- `meta_json.actions.<action>` — frames, fps, average duration, per-frame durations, loop flag, note and artifact paths

The Aseprite atlas export preserves per-frame durations and emits one `frameTag` per action (`<asset>-idle`, `<asset>-run`, …).

### Variant auto-selection (`quality.py`)
After normalization, `score_variants` scores each generated variant on canvas coverage, bounding-box fill, largest connected component, stray-pixel ratio, colour count and edge margin. For side-view characters (`humanoid`, `quadruped`, `winged`), symmetry is dropped and separated-leg plus grounded-feet terms are added; the top three are stored in `meta.candidate_ranking`. `pick_best_variant`/`rank_variants` choose deterministically; the winner is stored as `meta.selected_variant` and used for `preview.gif`, animation, and atlas export. A human can override it with `sfxg select` or the dashboard candidate strip.

---

## Video Animation Backend (Wan 2.2, experimental)

`pipeline.animate_asset(..., backend="video")` can replace procedural frames with a local
**Wan 2.2 TI2V-5B** clip (Apache 2.0). The still is nearest-neighbour upscaled onto a flat
magenta key background, animated at 480p with 4n+1 frames, then processed by
`spritefxgen/imaging/video.py`:

1. `key_out_background` removes the flat key colour and despills magenta edges.
2. `lock_background` applies a static silhouette mask from the clean first frame so the
   pink/purple background streaks Wan hallucinates after ~3 frames cannot leak into the sprite.
3. `stabilize_colors` matches each frame's colour statistics to frame 0.
4. `pixelize_frames` crops every frame to one shared square, median-filters, downsamples on
   one grid with `k_centroid_downscale`, and locks to the base sprite's dominant colours.
5. `register_frames` applies a single global offset so the median foot pivot lands on
   `(0.5, 0.78)` while preserving intended vertical motion.
6. `best_stable_segment` / `remove_flicker` / `find_loop_segment` trim drift, drop speckles
   and pick the smallest seam; `select_key_poses` returns contacts/passings for locomotion
   and anticipation/strike/impact/recovery for attacks.
7. A **fidelity gate** compares the bbox-normalized shape and colour histogram to the
   procedural idle frame on the same canvas. Clips below
   `animation.video.min_base_similarity` (default 0.60) are rejected and the action falls
   back to procedural.

**Production provider (`comfyui`):** Wan 2.2 I2V-A14B Q3_K_M GGUF + lightx2v 4-step LoRAs +
`styly-agents/Wan2-2-pixel-animate`, run through ComfyUI portable and the PainterI2V node.
832×480, 45 frames, 4 steps, DDIM, CFG 1.1, shift 5.0, motion amplitude 1.15. Measured on an
RTX 3080: **~157 s generation** after model load, **~12 GB peak VRAM** with `--lowvram`.
The default `motion_mode="rigid_loops"` uses the clip as a **motion reference** and rigidly
drives the original base sprite, preserving exact pixels/palette: banana walk 45 raw frames →
**37-frame 96×96 loop**, similarity **0.934**, stability 0.953, seam 0.011. One-shots stay
procedural. `motion_mode="render"` uses the LoRA frames directly, but it changes proportions
and colours. The provider starts/stops ComfyUI, polls `/history`, and calls `/free` so RD Flow
can load.

**Experimental provider (`wan`):** Wan 2.2 TI2V-5B via diffusers. It re-renders the character
into a smooth 3D look and drifts; measured 480×480, 49 frames, 20 steps, 6.88 GB peak VRAM,
69 s load + 188 s generation. Use it only for motion previews.

Raw frames and per-frame hashes live in `assets/<id>/raw/<action>/clip.json`. Regen uses
`backend="replay"` to rebuild those frames without a GPU; banana-knight's 45-frame A14B walk
was verified byte-identical after regen. If the model is unavailable or a clip fails the gate,
the action falls back to procedural and the fallback is recorded in
`meta.actions.<action>.backend`.

`animation.event_fx` can map event names to pixelfx effects (for example
`{"hit": "impacts/hit-spark"}`), composited at the event frame.

---

## 10. Atlas Packing & Extrusion

### MaxRects Bin Packing (`spritefxgen/imaging/packer.py`)
- Employs `rectpack` using the MaxRects Bottom-Left / Short-Side-Fit (`MaxRectsBlsf`) algorithm.
- Disables rotation (`rotation=False`) to preserve pixel art integrity.
- Dynamically increases square power-of-two bin sizes ($64 \to 128 \to 256 \to \dots \to 4096$) until all frames fit.
- Tightens the final atlas dimensions to the smallest power-of-two bounding box containing all sprites.

### Extrusion Anti-Aliasing
When `--extrude` is enabled:
1. Each sprite is enlarged by 1px on all four sides.
2. The outer border pixels duplicate the edge pixels of the sprite.
3. The inner frame coordinates recorded in the Aseprite JSON remain exact:

$$\text{inner\_x} = \text{packed\_x} + 1, \quad \text{inner\_y} = \text{packed\_y} + 1$$

Game engines sampling the texture atlas with bilinear filtering or mipmapping sample the duplicated border rather than transparent background or adjacent sprites, completely eliminating texture seams.

---

## 10. Review & Visual Triage Subsystem

### Rubric Checks (`spritefxgen/review/rubric.py`)
1. **Silhouette Clarity:** Checks that sprite opacity occupies a balanced percentage of canvas area ($15\% - 85\%$).
2. **Palette Snap:** Verifies $100\%$ compliance with `palette.hex`. Any stray color is flagged as a blocker.
3. **Anchor Stability:** Asserts sprites align with the configured anchor plane without floating.
4. **Animation Looping:** For looping effects, verifies continuity between initial and final frames.

### Multimodal VLM Triage (`spritefxgen/review/vlm.py`)
- Sends `contact_1x.png` and preview frames to a local Ollama instance (default: `qwen3-vl:8b`).
- Evaluates form, readability, and visual appeal.
- Emits structured `{verdict, score, issues[]}` stored in the SQLite `reviews` table.
- **Human Authority Rule:** VLM triage can assign `pass`, `fix`, or `reject`, but can **never** transition an asset to `approved`. Only a human action (`sfxg approve` or Web UI) unlocks export eligibility.

---

## 11. Attribution & License Guardrails

Enforces Golden Rule 1:
- **Commercial-OK Images:** RD Flow 64 images are owned by the creator and may be shipped commercially.
- **No Weights in Exports:** Model files (`.safetensors`, `.bin`, `.pt`, `.onnx`, `.ckpt`) are strictly excluded from game exports.
- **No Training on Outputs:** RD Flow terms prohibit using outputs to train or distill AI models.
- **Auto-Generated `CREDITS.md`:** Auto-assembles:
  - PixelFX MIT License notice (Patch & Hugo Duprez).
  - RD Flow 64 commercial image terms notice.
  - Attribution rows for all CC0, LPC, and imported assets.
- **Export Safety Verifier:** Scans the `atlases/` export directory before finalization and raises an error if any model weights, vendor code, or fonts are detected.

---

## 12. Game Engine Integration

### Godot Engine (Godot 4+)
1. Copy `game.png` and `game.json` into your Godot project folder.
2. In Godot, use `AnimatedSprite2D`:
   - Create a new `SpriteFrames` resource.
   - Import frames from `game.json`. All animations defined in `frameTags` (e.g. `ice-frost-nova`) and still frames (`a-red-health-potion`) are imported automatically with correct durations and pivots.
3. In `Sprite2D`:
   - Select `game.png` as texture.
   - Enable **Region** and set coordinates from `game.json`.

### Phaser 3
```javascript
// Preload the atlas in your scene
function preload() {
  this.load.aseprite('gameAtlas', 'atlases/game.png', 'atlases/game.json');
}

function create() {
  // Add static sprite
  const potion = this.add.image(100, 100, 'gameAtlas', 'a-red-health-potion');

  // Create and play animation
  this.anims.createFromAseprite('gameAtlas', 'ice-frost-nova');
  const fx = this.add.sprite(300, 300, 'gameAtlas');
  fx.play('ice-frost-nova');
}
```

---

## 13. Configuration Reference

### `project.json`
```json
{
  "name": "SpriteFXGen Game",
  "size": 32,
  "anchor": "feet",
  "provider": "fake",
  "palette": {
    "id": "master",
    "colors": [
      "#1a1c23", "#3e3546", "#625565", "#966c6c",
      "#ab947a", "#697b5b", "#524b26", "#323c39",
      "#3f4f4f", "#798e87", "#c2d1c2", "#4d65b4",
      "#4d9be6", "#8fd3ff", "#45a383", "#82d4bb",
      "#a2f2d0", "#d1694a", "#e89973", "#ffce96",
      "#c74141", "#eb6b6b", "#ff9e9e", "#8c3b7a",
      "#ba6192", "#e894bf", "#6b3e26", "#a05b35",
      "#d98b59", "#4f3824", "#7a583a", "#b58d63"
    ]
  },
  "ollama": {
    "endpoint": "http://127.0.0.1:11434",
    "model": "qwen3-vl:8b"
  },
  "vendors": {
    "rdflow": "vendor/rd-flow-64",
    "pixelfx": "vendor/pixelfx",
    "weights": ""
  },
  "pixelorama": "",
  "fps": 12
}
```

### Environment Variables
- `SFXG_WORKSPACE`: Override workspace directory path.
- `SFXG_PROVIDER`: Default provider fallback (`fake`, `rdflow`).
- `OLLAMA_HOST`: Local Ollama API address (default: `http://127.0.0.1:11434`).
