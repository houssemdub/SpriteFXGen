# SpriteFXGen

Local-first sprite, procedural VFX, and texture atlas pipeline.
Drives an organized game asset workflow: **spec → generate → normalize → review → approve → export**.
Fully offline after setup; $0 runtime cost; zero paid APIs.

> **Full Documentation:** See [DOCS.md](DOCS.md) for complete technical architecture, API schema, imaging algorithms, and game engine integration guides.

---

## Examples

Every sprite below was generated locally by this pipeline with RD Flow 64, palette-snapped,
and normalized to a 64×64 character canvas. Contact sheets show the four candidate variants
produced per prompt; the quality scorer picks the hero automatically, and the human can
override it with `sfxg select <id> --variant N`. Full outputs live in the gitignored
`project/assets/` workspace; copies are kept in [`docs/examples/`](docs/examples).

### Featured: Banana Knight

| Banana Knight — four generated variants |
|:---:|
| <img src="docs/examples/banana-knight.png" width="720" alt="Banana Knight — four generated variants"> |
| Humanoid rig · `rdflow` · procedural idle/attack + **Wan video walk** |

| Humanoid rig · `rdflow` · **rigid Wan-motion walk + procedural attack** |

### Animation Backends

The default **procedural** backend is CPU-only and deterministic. The AI path is now
**Wan 2.2 I2V-A14B + `Wan2-2-pixel-animate`** (ComfyUI portable) used as a **motion
reference**, not as the final texture. `motion_mode="rigid"` measures the clip's leg/body
motion and drives the **original base sprite** with rigid pastes: the output keeps the exact
sprite pixels, palette and hard pixel grid (banana walk: 45 raw frames → **37-frame** 96×96
loop, similarity **0.934**, stability 0.953, seam 0.011). One-shots (attack, jump, hurt,
death) stay procedural because their pose changes cannot be expressed by a rigid puppet.
The LoRA's raw re-render mode is still available (`motion_mode="render"`), but it changes
proportions and colours, so it is not the default.

The older **Wan 2.2 TI2V-5B** backend remains experimental and fidelity-gated.

| Banana Knight — rigid AI-motion walk | Banana Knight — procedural attack | Crystal Slime — walk |
|:---:|:---:|:---:|
| <img src="docs/examples/banana-knight-walk-wan.gif" width="160" alt="Banana Knight rigid Wan-motion walk with exact sprite colours"> | <img src="docs/examples/banana-knight-attack.gif" width="160" alt="Banana Knight procedural attack"> | <img src="docs/examples/crystal-slime-walk.gif" width="160" alt="Crystal Slime walk"> |

Measured on the RTX 3080: 832×480, 45 frames, 4 steps, **~157 s generation** after model load,
peak **~12 GB VRAM** with ComfyUI `--lowvram`. A strict 10 GB budget needs Q2_K quants or
`--novram` (slower). The 5B probe still fits 6.88 GB and remains available for motion previews.

### Generated Sprites

| Banana Knight | Arcane Knight | Ember Fox |
|:---:|:---:|:---:|
| <img src="docs/examples/banana-knight.png" width="360" alt="Banana Knight — four generated variants"> | <img src="docs/examples/arcane-knight.png" width="360" alt="Arcane Knight — four generated variants"> | <img src="docs/examples/ember-fox.png" width="360" alt="Ember Fox — four generated variants"> |
| Humanoid · `rdflow` | Winged humanoid · `rdflow` | Quadruped · `rdflow` |

| Crystal Slime | Thunder Boar | Radiant Moth |
|:---:|:---:|:---:|
| <img src="docs/examples/crystal-slime.png" width="360" alt="Crystal Slime — four generated variants"> | <img src="docs/examples/thunder-boar.png" width="360" alt="Thunder Boar — four generated variants"> | <img src="docs/examples/radiant-moth.png" width="360" alt="Radiant Moth — four generated variants"> |
| Blob anatomy · `rdflow` | Quadruped · `rdflow` | Winged · `rdflow` |

| Storm Harpy | Moss Slime | Black Bat | Dragon Hybrid |
|:---:|:---:|:---:|:---:|
| <img src="docs/examples/storm-harpy.png" width="270" alt="Storm Harpy — four generated variants"> | <img src="docs/examples/moss-slime.png" width="270" alt="Moss Slime — four generated variants"> | <img src="docs/examples/black-bat.png" width="270" alt="Black Bat — four generated variants"> | <img src="docs/examples/dragon-hybrid.png" width="270" alt="Dragon Hybrid — four generated variants"> |
| Winged · `rdflow` | Blob · `rdflow` | Winged · `rdflow` | Exported · `rdflow` |

### Action States

The procedural backend silhouette-rigs a still into nine tuned states (**idle**, **afk**,
**walk**, **run**, **crouch**, **jump**, **attack**, **hurt**, **death**). The video backend
replaces any subset with Wan clips while keeping the same action canvas, timings and events.

| Banana Knight — Idle | Banana Knight — Attack | Crystal Slime — Walk |
|:---:|:---:|:---:|
| <img src="docs/examples/banana-knight-idle.gif" width="160" alt="Banana Knight idle"> | <img src="docs/examples/banana-knight-attack.gif" width="160" alt="Banana Knight attack"> | <img src="docs/examples/crystal-slime-walk.gif" width="160" alt="Crystal Slime walk"> |

| Thunder Boar — Run | Radiant Moth — Walk | Ember Fox — Run |
|:---:|:---:|:---:|
| <img src="docs/examples/thunder-boar-walk.gif" width="160" alt="Thunder Boar walk"> | <img src="docs/examples/radiant-moth-walk.gif" width="160" alt="Radiant Moth walk"> | <img src="docs/examples/ember-fox-run.gif" width="160" alt="Ember Fox run"> |

| Arcane Knight — Idle | Arcane Knight — Walk | Arcane Knight — Attack |
|:---:|:---:|:---:|
| <img src="docs/examples/arcane-knight-idle.gif" width="160" alt="Arcane Knight idle"> | <img src="docs/examples/arcane-knight-walk.gif" width="160" alt="Arcane Knight walk"> | <img src="docs/examples/arcane-knight-attack.gif" width="160" alt="Arcane Knight attack"> |

> Generated images follow the RD Flow image license (commercial use permitted); the model and
> weights are never shipped. Wan 2.2 is Apache 2.0. Every export contains an auto-generated
> `CREDITS.md` with attribution.

---

## Milestone Progress

All project milestones defined in `SPEC.md` are completed, tested, and tagged in git:

| Milestone | Scope | Acceptance Gate | Status |
|---|---|---|---|
| **M0 Scaffold** | Project init, SQLite DB, doctor checks, environment validation | `test_m0.py` | Passed (`m0`) |
| **M1 Stills** | Diffusion generation, `k-centroid` downscaling, palette lock, `regen` | `test_m1.py` | Passed (`m1`) |
| **M2 FX** | PixelFX authoring, render, check gate, act timing | `test_m2.py` | Passed (`m2`) |
| **M3 Review** | Contact sheets, preview GIFs, rubric/VLM triage, human approval gate | `test_m3.py` | Passed (`m3`) |
| **M4 Export** | MaxRects packing, extrusion, Aseprite JSON-hash, `CREDITS.md` | `test_m4.py` | Passed (`m4`) |
| **M5 Dashboard** | Single-file UI, 5 tabs, dark/light toggle, SSE progress, Settings API | `test_m5.py` | Passed (`m5`) |
| **M6 Imports** | CC0/LPC sprite pack slicing, palette snapping, license attribution | `test_m6.py` | Passed (`m6`) |
| **M7 Polish** | Batch queue, Pixelorama round-trip, CLI documentation, quickstart | `test_m7.py` | Passed (`m7`) |

## Key Features

- **Diffusion Sprites:** RD Flow 64 integration generating 64×64 pixel art sprites with palette locking and deterministic seeds. Character generation defaults to RD Flow's native 64px.
- **Dual Animation Backends:** A silhouette-aware procedural auto-rig (CPU, deterministic) and a local **Wan 2.2 I2V-A14B + `Wan2-2-pixel-animate`** motion-reference backend through ComfyUI/GGUF. The default video mode is **rigid transfer**: the AI clip drives the original base sprite's legs/body, preserving exact pixels and palette (banana walk similarity 0.934). One-shots stay procedural; the 5B TI2V path remains experimental and fidelity-gated.
- **Larger Action Canvas:** Actions render on a shared 96×96 canvas for a 64px still, with one fixed foot pivot, so jumps, lunges and weapon arcs have room and atlas pivots stay stable.
- **Video-to-Pixel Refiner:** Pure functions key out the background, pixelize every frame on one grid, palette-lock, stabilize the foot pivot, remove single-frame speckle, pick a clean loop seam and select key poses.
- **Side-View Quality Scoring:** Symmetry is dropped for side-view characters; separated legs, visible feet and silhouette cleanliness pick the hero variant. The top three candidates are stored and can be chosen in the dashboard.
- **Procedural VFX:** Pixelfx integration rendering combat, elemental, and environmental VFX into Aseprite-compatible sprite sheets with preserved act timing. Event-triggered pixelfx layers can be composited onto video frames.
- **Image Normalization:** Pure functional imaging pipeline (`k-centroid` downscaling, palette snapping, bounding box trimming, feet-anchor canvas framing, optional 1px outlines with a bottom margin).
- **Automated Contact Sheets:** Every asset gets `contact_1x.png`, `contact_3x.png` (nearest-neighbor), and animated `preview.gif`.
- **Review & Triage:** Local VLM triage via Ollama (still plus action filmstrips, foot-sliding and loop-seam checks) or programmatic rubric checks. **Human approval is always the final gate.**
- **Atlas Packing:** MaxRects rectangle bin packing into unified power-of-two PNG atlases and Aseprite JSON-hash manifests compatible with Godot, Phaser, and Unity, with optional 1px border extrusion, per-frame durations, loop flags and gameplay events.
- **Automatic Credits:** Generated `CREDITS.md` with pixelfx MIT notices, RD Flow commercial image terms, Wan Apache-2.0 notice, and CC0/LPC attribution rows. Strict safety checks guarantee no weights or vendor code escape into game exports.
- **Local Dashboard:** Single-file inline web UI on `http://127.0.0.1:8710` with dark/light themes, card grid, side-by-side 1×/3× inspection, top-3 candidate picker, and live Server-Sent Events (SSE) progress.
- **Sprite Pack Imports:** Slice CC0/LPC sprite sheets with automatic palette conversion and metadata tracking.
- **Batch Queue & Pixelorama:** Batch generation from manifest files with SQLite job logging and Pixelorama editing round-trip.

---

## Golden Rules

1. **Licenses:** RD Flow 64 *images* are commercial-OK; the *model* is not shippable. Wan 2.2 is Apache 2.0. Game exports contain only asset files and auto-generated `CREDITS.md`. Outputs must never be used as AI training data.
2. **GPU Discipline:** Exactly one GPU job at a time via a global lock. The 10 GB budget is the baseline; the A14B pixel-LoRA path peaks at ~12 GB with ComfyUI `--lowvram` and fits a 12 GB card (use Q2_K or `--novram` for a strict 10 GB limit). The 5B probe peaks at 6.88 GB. Both unload before RD Flow or Ollama.
3. **Reproducibility:** Procedural generation and effects are strictly seeded and byte-identical. Video actions store raw clip frames under `assets/<id>/raw/<action>/` (with hashes) and replay them; drifting 5B clips are rejected by the fidelity gate and fall back to procedural.
4. **Safety:** Subprocesses use list arguments without `shell=True`. Server binds strictly to `127.0.0.1`. Zero telemetry.
5. **Human Approval:** VLM only triages; human approval (`sfxg approve`) is required before an asset can be exported.

---

## Setup & Installation

```bash
# 1. Clone repository and vendor dependencies
git clone https://github.com/Retro-Diffusion/rd-flow-64 vendor/rd-flow-64
git clone https://github.com/patch-gg/pixelfx vendor/pixelfx

# 2. Set up Python environment (Python 3.11 - 3.13)
py -3.12 -m venv .venv
.\.venv\Scripts\activate

# 3. Install PyTorch with CUDA support and dependencies
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r vendor/rd-flow-64/requirements.txt
pip install -e .[dev]

# 4. Verify system, CUDA, and vendor components
sfxg doctor
```

### Optional: Wan 2.2 I2V-A14B + pixel-animate LoRA (ComfyUI)

The production video backend is local ComfyUI portable with three pieces:

```bash
# 1. ComfyUI portable (~4.6 GB extracted) + custom nodes
#    extract ComfyUI_windows_portable_nvidia.7z to vendor/comfyui-portable/
git clone https://github.com/city96/ComfyUI-GGUF vendor/comfyui-portable/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI-GGUF
git clone https://github.com/princepainter/ComfyUI-PainterNodes vendor/comfyui-portable/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI-PainterNodes
vendor/comfyui-portable/ComfyUI_windows_portable/python_embeded/python.exe -m pip install gguf soundfile

# 2. Wan 2.2 I2V-A14B Q3_K_M GGUF expert pair
hf download bullerwins/Wan2.2-I2V-A14B-GGUF \
  --include "wan2.2_i2v_high_noise_14B_Q3_K_M.gguf" \
  --include "wan2.2_i2v_low_noise_14B_Q3_K_M.gguf" --local-dir vendor/wan14b-gguf

# 3. Text encoder, VAE, 4-step LoRAs, and the pixel-animate adapter
hf download Comfy-Org/Wan_2.2_ComfyUI_Repackaged \
  --include "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
  --include "split_files/vae/wan_2.1_vae.safetensors" \
  --include "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors" \
  --include "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors" \
  --local-dir vendor/wan14b-comfy
hf download styly-agents/Wan2-2-pixel-animate \
  --include "wan2.2_animate_adapter_model.safetensors" --local-dir vendor/wan2.2-pixel-lora
```

`extra_model_paths.yaml` points ComfyUI at those folders. The provider starts the server,
submits a PainterI2V graph (45 frames, 4 steps, DDIM, CFG 1.1, shift 5.0, motion amplitude
1.15), waits for `/history`, and calls `/free` so RD Flow can load afterwards.

The older **Wan 2.2 TI2V-5B** diffusers path remains available with
`--video-provider wan`, but it is a motion preview only: it re-renders the character and
drifts. The refiner masks to the base silhouette, snaps to the base's dominant colours, and
rejects clips below the fidelity threshold.

---

## Quickstart (M1 Reproducibility)

Run the following commands to initialize a project, generate sprites, review, approve, and export:

```bash
# 1. Initialize workspace and SQLite database
sfxg init

# 2. Generate a 64x64 character with four variants (or --size 32 for items)
sfxg add "ember fox spirit" --kind still --size 64 --seed 7 --n 4 --provider rdflow --animate

# 3. Verify byte-for-byte reproducibility (procedural actions re-render; video replays)
sfxg regen ember-fox-spirit

# 4. Optional AI animation (Wan 2.2 A14B + pixel-animate LoRA, ComfyUI)
sfxg animate ember-fox-spirit --actions walk --backend video --video-provider comfyui

# 5. Triage and review
sfxg review ember-fox-spirit

# 6. Human approval gate
sfxg approve ember-fox-spirit --note "approved for game"

# 7. Export unified power-of-two texture atlas + Aseprite JSON + CREDITS.md
sfxg export --atlas game --padding 2 --extrude

# 8. Launch the local web dashboard
sfxg serve
```

---

## CLI Reference

| Command | Description |
|---|---|
| `sfxg init [--name NAME]` | Initialize workspace (`project.json`, `palette.hex`, `sfxg.db`). |
| `sfxg doctor [--json]` | Validate Python, Node, PyTorch, CUDA, VRAM, vendors, weights, and DB. |
| `sfxg status` | List assets in the library and their pipeline states. |
| `sfxg add <prompt> [--size N] [--seed S] [--n N] [--anchor feet\|center\|top]` | Generate and normalize still sprites; characters default to 64px. |
| `sfxg animate <id> [--actions all\|…] [--fps 0] [--backend procedural\|video] [--video-provider comfyui\|wan\|fake]` | Synthesize nine tuned actions with the rig or a local Wan 2.2 video model. |
| `sfxg select <id> --variant N` | Override the quality-ranked hero variant and rebase previews/actions. |
| `sfxg regen <id>` | Rebuild an asset from metadata (video actions replay stored raw clips). |
| `sfxg review <id> [--vlm/--no-vlm]` | Triage with the rubric and optional local Ollama VLM (stills + action filmstrips). |
| `sfxg approve <id> [--note NOTE]` | Transition asset state to `approved` (human approval gate). |
| `sfxg reject <id> [--reason REASON]` | Transition asset state to `rejected`. |
| `sfxg fx list [filter]` | List available pixelfx procedural effects. |
| `sfxg fx new <category>/<name> [--loop]` | Scaffold a new procedural effect in `project/fx/`. |
| `sfxg fx check <category>/<name>` | Run pixelfx animation and safety checks. |
| `sfxg fx render <category>/<name> [--seed S]` | Render effect with master palette into library. |
| `sfxg import <file> --grid N [--license LIC] [--credit AUTHOR]` | Slice and normalize a CC0/LPC sprite pack. |
| `sfxg export [--atlas NAME] [--padding N] [--extrude]` | Pack approved assets into an atlas and generate `CREDITS.md`. |
| `sfxg batch <manifest.json> [--provider fake\|rdflow]` | Execute batch sprite generation with job logging. |
| `sfxg edit <id> [--reimport PATH]` | Open sprite in Pixelorama or reimport and re-normalize edited PNG. |
| `sfxg serve [--host 127.0.0.1] [--port 8710]` | Launch local web dashboard and REST API. |

---

## Game Engine Integration

Exported atlases (`sfxg export --atlas game --extrude`) generate standard power-of-two PNG images and Aseprite JSON-hash manifests with per-frame durations, pivots, loop flags and gameplay events.

### Godot 4+
- Drop `atlases/game.png` and `atlases/game.json` into your Godot project.
- Use `AnimatedSprite2D` with a `SpriteFrames` resource — animation tags (`ice-frost-nova`) and still frames (`a-red-health-potion`) are recognized automatically with frame durations and pivots.

### Phaser 3
```javascript
preload() {
  this.load.aseprite('game', 'atlases/game.png', 'atlases/game.json');
}

create() {
  // Static sprite:
  this.add.image(100, 100, 'game', 'a-red-health-potion');

  // Animated effect:
  this.anims.createFromAseprite('game', 'ice-frost-nova');
  const fx = this.add.sprite(200, 200, 'game');
  fx.play('ice-frost-nova');
}
```

---

## Testing

```bash
# Run CPU test suite (fast, offline, fake provider, fake video provider)
pytest -m "not gpu"

# Run real RTX GPU generation gate
pytest -m gpu

# Code quality and style checks
ruff check . && ruff format --check .
```
