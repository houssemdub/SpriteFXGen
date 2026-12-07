# SpriteFXGen

Local-first sprite, procedural VFX, and texture atlas pipeline.
Drives an organized game asset workflow: **spec → generate → normalize → review → approve → export**.
Fully offline after setup; $0 runtime cost; zero paid APIs.

> **Full Documentation:** See [DOCS.md](DOCS.md) for complete technical architecture, API schema, imaging algorithms, and game engine integration guides.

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

- **Diffusion Sprites:** RD Flow 64 integration generating 64×64 pixel art sprites with palette locking and deterministic seeds.
- **Procedural Action Animations:** A silhouette-aware auto-rig engine turns any still sprite into nine game-ready states: **Idle**, **AFK**, **Walk**, **Run**, **Crouch**, **Jump**, **Attack**, **Hurt**, and **Death**. It infers humanoid, winged, quadruped or blob anatomy, then inverse-warps the original pixels so limbs never tear, holes never open, and every frame stays palette-locked.
- **Automatic Variant Picking:** Deterministic quality scoring measures silhouette fill, connectedness, stray pixels, symmetry and canvas margins to choose the cleanest generation as the hero variant.
- **Procedural VFX:** Pixelfx integration rendering combat, elemental, and environmental VFX into Aseprite-compatible sprite sheets with preserved act timing.
- **Image Normalization:** Pure functional imaging pipeline (`k-centroid` downscaling, palette snapping, bounding box trimming, feet-anchor canvas framing, optional 1px outlines).
- **Automated Contact Sheets:** Every asset gets `contact_1x.png`, `contact_3x.png` (nearest-neighbor), and animated `preview.gif`.
- **Review & Triage:** Local VLM triage via Ollama or programmatic rubric checks. **Human approval is always the final gate.**
- **Atlas Packing:** MaxRects rectangle bin packing into unified power-of-two PNG atlases and Aseprite JSON-hash manifests compatible with Godot, Phaser, and Unity, with optional 1px border extrusion.
- **Automatic Credits:** Generated `CREDITS.md` with pixelfx MIT notices, RD Flow commercial image terms, and CC0/LPC attribution rows. Strict safety checks guarantee no weights or vendor code escape into game exports.
- **Local Dashboard:** Single-file inline web UI on `http://127.0.0.1:8710` with dark/light themes, card grid, side-by-side 1×/3× inspection, and live Server-Sent Events (SSE) progress.
- **Sprite Pack Imports:** Slice CC0/LPC sprite sheets with automatic palette conversion and metadata tracking.
- **Batch Queue & Pixelorama:** Batch generation from manifest files with SQLite job logging and Pixelorama editing round-trip.

---

## Sprite Examples

Every sprite below was generated locally by the pipeline, palette-snapped, and normalized to a
feet-anchored 32×32 canvas. Contact sheets show the four candidate variants produced per prompt
before the quality scorer picks a hero variant. Full outputs live in the gitignored
`project/assets/` workspace; copies are kept in [`docs/examples/`](docs/examples) for documentation.

### Generated Sprites

| Arcane Knight | Ember Fox | Storm Harpy |
|:---:|:---:|:---:|
| <img src="docs/examples/arcane-knight.png" width="360" alt="Arcane Knight — four generated variants"> | <img src="docs/examples/ember-fox.png" width="360" alt="Ember Fox — four generated variants"> | <img src="docs/examples/storm-harpy.png" width="360" alt="Storm Harpy — four generated variants"> |
| Winged humanoid · `rdflow` | Quadruped · `rdflow` | Winged · `rdflow` |

| Moss Slime | Black Bat | Dragon Hybrid |
|:---:|:---:|:---:|
| <img src="docs/examples/moss-slime.png" width="360" alt="Moss Slime — four generated variants"> | <img src="docs/examples/black-bat.png" width="360" alt="Black Bat — four generated variants"> | <img src="docs/examples/dragon-hybrid.png" width="360" alt="Dragon Hybrid — four generated variants"> |
| Blob anatomy · `rdflow` | Winged · `rdflow` | Exported · `rdflow` |

### Procedural Action States

`sfxg animate <id> --actions all` silhouette-rigs a still sprite into nine tuned states
(**idle**, **afk**, **walk**, **run**, **crouch**, **jump**, **attack**, **hurt**, **death**).
Each frame is inverse-warped from the original pixels, so the silhouette stays intact and
palette-locked. The GIFs below are the exact per-state outputs.

| Arcane Knight — Idle | Arcane Knight — Walk | Arcane Knight — Attack |
|:---:|:---:|:---:|
| <img src="docs/examples/arcane-knight-idle.gif" width="160" alt="Arcane Knight idle animation"> | <img src="docs/examples/arcane-knight-walk.gif" width="160" alt="Arcane Knight walk animation"> | <img src="docs/examples/arcane-knight-attack.gif" width="160" alt="Arcane Knight attack animation"> |

| Ember Fox — Run | Ember Fox — Attack |
|:---:|:---:|
| <img src="docs/examples/ember-fox-run.gif" width="160" alt="Ember Fox run animation"> | <img src="docs/examples/ember-fox-attack.gif" width="160" alt="Ember Fox attack animation"> |

> Generated images follow the RD Flow image license (commercial use permitted); the model and
> weights are never shipped. Every export contains an auto-generated `CREDITS.md` with attribution.

---

## Golden Rules

1. **Licenses:** RD Flow 64 *images* are commercial-OK; the *model* is not shippable. Game exports contain only asset files and auto-generated `CREDITS.md`. Outputs must never be used as AI training data.
2. **GPU Discipline:** Exactly one GPU job at a time via global async lock. Budget: 10 GB VRAM. RD Flow unloads after each batch before Ollama vision runs.
3. **Reproducibility:** All generation and procedural effects are strictly seeded. `sfxg regen <id>` is guaranteed byte-identical.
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

---

## Quickstart (M1 Reproducibility)

Run the following commands to initialize a project, generate sprites, review, approve, and export:

```bash
# 1. Initialize workspace and SQLite database
sfxg init

# 2. Generate a 32x32 still sprite (4 variants, seed 7)
sfxg add "a red health potion" --kind still --size 32 --seed 7 --n 4

# 3. Verify byte-for-byte reproducibility
sfxg regen a-red-health-potion

# 4. Triage and review
sfxg review a-red-health-potion

# 5. Human approval gate
sfxg approve a-red-health-potion --note "approved for game"

# 6. Render and approve a procedural visual effect
sfxg fx render ice/frost-nova
sfxg approve ice-frost-nova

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
| `sfxg add <prompt> [--size N] [--seed S] [--n N] [--anchor feet\|center\|top]` | Generate and normalize still sprites. |
| `sfxg animate <id> [--actions all\|idle,afk,walk,run,crouch,jump,attack,hurt,death] [--fps 0]` | Synthesize nine tuned procedural animations; `--fps 0` uses per-action timing. |
| `sfxg regen <id>` | Re-generate an asset byte-for-byte from its stored metadata. |
| `sfxg review <id> [--vlm/--no-vlm]` | Triage an asset with visual rubric and local Ollama VLM. |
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

Exported atlases (`sfxg export --atlas game --extrude`) generate standard power-of-two PNG images and Aseprite JSON-hash manifests.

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
# Run CPU test suite (fast, offline, fake provider)
pytest -m "not gpu"

# Run real RTX GPU generation gate
pytest -m gpu

# Code quality and style checks
ruff check . && ruff format --check .
```
