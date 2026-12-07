# SpriteFXGen — Build Spec

**Product:** a local-first app (CLI `sfxg` + web dashboard on `127.0.0.1:8710`) that takes a game's asset manifest and drives an organized pipeline — **spec → generate → normalize → review → approve → export** — producing game-ready sprites, VFX, and atlases. Fully offline after setup; no paid APIs.

## Non-negotiables (bake into the code)

1. **License guardrails:** RD Flow 64 images are commercial-OK, but the model must never be bundled into exported game output, and outputs must never be used as training data. Auto-generate `CREDITS.md`: pixelfx MIT notice, LPC CC-BY-SA attribution rows, CC0 sources.
2. **GPU discipline:** one GPU job at a time (asyncio lock). RD Flow peaks ~6.6 GB; optional Ollama vision review runs *after* generation unloads. Never co-load.
3. **Reproducibility:** every asset stores provider, full caption/prompt, seed, palette hash, and params. `sfxg regen <asset-id>` must reproduce it exactly. Procedural actions are re-rendered deterministically; video actions rebuild byte-identically from the **stored raw clip frames + hashes** in `assets/<id>/raw/<action>/`. Cross-machine video generation is not byte-identical, so the stored clip — not the model — is the reproducibility anchor.
4. **Safety:** subprocess with list args (no `shell=True`), kebab-case id validation, path-traversal guards, server binds localhost only.

## Stack

- Python 3.11+: `typer` (CLI), `fastapi` + `uvicorn` (API/dashboard), `pillow`, `numpy`, `rectpack` (atlas packing), `httpx` (Ollama), `torch` (RD Flow), stdlib `sqlite3`.
- Vendored: `vendor/rd-flow-64` (weights auto-download), `vendor/pixelfx` (Node 20+ runs its `tools/*.mjs`).
- Optional: Ollama + a quantized Qwen3-VL for automated visual review; Pixelorama for manual touch-ups (app just launches it and re-imports).

## Layout

```
spritefxgen/
  cli.py  server.py  config.py  db.py  queue.py
  pipeline.py            # state machine + stage runners
  providers/  base.py  rdflow.py  pixelfx.py  imports.py  wan.py  fake.py
  imaging/    normalize.py  contactsheet.py  packer.py  palette.py
              animator.py  quality.py  video.py  eventfx.py
  review/     vlm.py  rubric.py
  web/        index.html      # SINGLE file, inline CSS/JS, no CDN
project/                   # per-game workspace created by `sfxg init`
  project.json  palette.hex  assets/  fx/  atlases/  CREDITS.md  sfxg.db
```

## Animation backends (approved 2026-12-07)

Two backends sit behind `pipeline.animate_asset`:

- **`procedural`** (default, CPU-only): silhouette-aware rig warping with nine tuned
  actions. Deterministic and byte-identical on every machine.
- **`video`** (GPU, optional): two local providers behind one interface.
  - **`comfyui` (production):** **Wan 2.2 I2V-A14B** Q3_K_M GGUF expert pair + the
    `styly-agents/Wan2-2-pixel-animate` LoRA, run in ComfyUI portable with PainterI2V.
    832×480, 45 frames, 4 steps, DDIM, CFG 1.1, shift 5.0, motion amplitude 1.15.
    Measured on the RTX 3080: ~157 s generation after model load, peak ~12 GB with
    `--lowvram`. A strict 10 GB budget needs Q2_K or `--novram`.
  - **Default `motion_mode="rigid_loops"`:** the AI clip is a **motion reference** only.
    Rigid pastes drive the original base sprite's legs/body, preserving exact pixels,
    palette and hard pixel grid. Banana walk: 45 raw frames → **37-frame 96×96 loop**,
    similarity **0.934**, stability 0.953, seam 0.011. One-shots (attack/jump/hurt/death)
    stay procedural because a rigid puppet cannot express their pose changes.
    `motion_mode="render"` uses the LoRA's re-rendered frames instead (available, but it
    changes proportions/colours).
  - **`wan` (experimental):** Wan 2.2 TI2V-5B via diffusers with sequential offload.
    It re-renders the character and drifts; it is a motion preview only.
  - Render mode feeds `imaging/video.py`: base-silhouette masking, dominant-colour palette
    locking, median cleanup, one global foot-pivot registration, speckle removal, loop-seam
    selection and key-pose selection. Rigid mode uses `rigid_motion_frames()` for the
    base-texture transfer.
  - A **fidelity gate** compares the processed clip's bbox-normalized appearance to the
    procedural idle reference. Clips below `animation.video.min_base_similarity` (default
    0.60) are rejected and the action falls back to procedural.
  - Raw frames and per-frame hashes are stored under `assets/<id>/raw/<action>/`. `sfxg regen`
    replays them (`backend=replay`) without a GPU and is byte-identical.
- Both backends share the larger action canvas (96×96 for a 64×64 still), the fixed
  foot pivot `(0.5, 0.78)`, per-action durations and events, and the same atlas tags.
- Pixelfx event layers may be configured under `animation.event_fx` (for example
  `{"hit": "impacts/hit-spark", "land": "impacts/heavy-landing"}`) and are composited
  onto video frames at the metadata event frame.

## Data model (SQLite)

- `assets(id, kind[still|fx|anim|tile], name, status, w, h, anchor, palette_id, provider, meta_json, path)`
- `jobs(id, asset_id, stage, state, log, error)` · `palettes(id, name, colors_json)` · `reviews(id, asset_id, reviewer[vlm|human], verdict, issues_json)` · `atlases(id, name, png_path, json_path)`
- Status flow: `draft → generating → normalizing → review → approved|rejected → exported`

## Provider contract

```python
class Provider(Protocol):
    def generate(self, spec: AssetSpec, seed: int, n: int) -> list[GeneratedImage]: ...
    def metadata(self) -> dict: ...  # stored verbatim for regen
```

**rdflow.py** — the stills workhorse (characters, items, icons, creatures):

```python
from rdflow import Pipeline

pipe = Pipeline.load()  # lazy singleton, unload() after batch
imgs = pipe(caption, n=4, seed=spec.seed)  # 64×64 RGBA PIL images
# palette kwarg per vendor README: pass master palette so every pixel uses it
```

Critical: RD Flow needs **120–200 word captions**. `captions.py` expands the user's one-liner using the repo's shipped caption-writer system prompt via Ollama (or accepts `--caption` from the driving agent). Short prompts = bad art; make expansion the default.

**pixelfx.py** — VFX, no JS written:

```python
subprocess.run(
    ["node", "tools/render.mjs", fx_id, "--sheet", "--opts", json.dumps({"palette": ramp})],
    cwd=VENDOR_PIXELFX,
    check=True,
    capture_output=True,
)
```

Wrap `list / new / render / check / act`. Map the master palette to a dark→bright ramp. Ingest the emitted sheet + Aseprite-style JSON (incl. `meta.pixelfx.act` hit-timing) into the library. New effects: `new.mjs` scaffold → the driving agent edits the file → `render` → `check` must pass before status leaves `generating`.

**imports.py** — CC0/LPC packs: slice sheets (grid or auto), normalize, write attribution rows. (Stretch: LPC layer compositing from the assets repo with Pillow.)

## Imaging

- `normalize.py`: k-centroid downscale (64→32 etc.), palette snap (post-pass for imports; RD Flow already palette-locked), trim/pad to manifest canvas, feet-anchor enforcement, optional 1px outline.
- `contactsheet.py`: every asset gets `contact_1x.png`, `contact_3x.png` (nearest-neighbor), `preview.gif`.
- `packer.py`: rectpack MaxRects → **Aseprite json-hash atlas** (frames, durations, frameTags, pivots) — one format Godot/Unity/Phaser all read. Padding/extrude options.

## Review

`vlm.py` posts contact sheet + GIF frames to Ollama with a fixed rubric (silhouette at 1×, palette violations, anchor drift, animation foot-sliding, seam/empty-end for loops) → structured `{verdict, issues[]}` stored in `reviews`. **Human approval is always the final gate** — VLM only triages.

## Dashboard (single inline HTML file)

Modern SaaS style: **dark/light toggle, card grid library with status badges, tabs: Library · Generate · Review · Atlases · Settings**, live job progress via SSE, side-by-side 1×/3× viewer with approve/reject buttons, Settings edits `project.json` (palette, sizes, anchors, Ollama endpoint, vendor paths). No external assets, no CDN.

## CLI

```
sfxg init / doctor          # workspace + checks: node, torch+cuda, VRAM, vendors, weights
sfxg add "red health potion" --kind still --size 32 --seed 7
sfxg fx new arcane/my-spell / sfxg fx render <id> / sfxg fx check <id>
sfxg import pack.png --grid 16 --license CC0 --credit "Kenney"
sfxg review <id> / sfxg approve <id> / sfxg reject <id>
sfxg export --atlas game --padding 2 --extrude
sfxg regen <id> / sfxg serve
sfxg batch manifest.json / sfxg edit <id> [--reimport path]
```

> **Full Documentation:** See `DOCS.md` for comprehensive technical details, API endpoints, algorithms, and integration guides.

## Milestones (each must pass its acceptance test before the next)

- **M0 Scaffold:** `sfxg init` creates workspace + DB; `sfxg doctor` reports GPU/VRAM/vendors green.
- **M1 Stills:** `sfxg add "a red health potion" --n 4` → 4 normalized 32×32 palette-locked PNGs + contact sheet in library; `regen` byte-identical.
- **M2 FX:** render `ice/frost-nova` with master palette → sheet+JSON ingested; `check` passes; `act` timing preserved in meta.
- **M3 Review:** contact sheets/GIFs auto-built; VLM triage optional; approve/reject via CLI and API.
- **M4 Export:** `sfxg export` → one atlas PNG + Aseprite JSON loadable in Phaser/Godot; `CREDITS.md` correct.
- **M5 Dashboard:** full UI, SSE progress, dark/light, settings persisted.
- **M6 Imports:** CC0 pack sliced/normalized/credited. **M7 Polish:** batch queue, Pixelorama round-trip, docs.

## Setup (doctor verifies all)

```bash
git clone https://github.com/Retro-Diffusion/rd-flow-64 vendor/rd-flow-64
git clone https://github.com/patch-gg/pixelfx vendor/pixelfx
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r vendor/rd-flow-64/requirements.txt
pip install typer fastapi uvicorn pillow numpy rectpack httpx
```

