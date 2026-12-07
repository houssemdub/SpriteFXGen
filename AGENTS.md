<!-- AGENTS.md -->
# AGENTS.md — SpriteFXGen

Local-first sprite pipeline: CLI `sfxg` + dashboard on `127.0.0.1:8710`.
Python core; Node exists only to run vendored pixelfx tools. $0, offline after setup.

**Authority order:** `SPEC.md` > this file > `skills/` > `BUILDLOG.md` history.
Load the matching `skills/*/SKILL.md` before caption writing, effect authoring, or review.

## Golden rules — never violate
1. **Licenses.** RD Flow 64 *images* are commercial-OK; the *model* is not shippable.
   Exports contain assets + `CREDITS.md` only — never weights, vendor code, or pixelfx
   `gallery/fonts`. Never use outputs as training data. `CREDITS.md` is auto-generated:
   pixelfx MIT notice, LPC CC-BY-SA/GPL attribution rows, CC0 sources.
2. **GPU discipline.** One GPU job at a time (global asyncio lock). Unload RD Flow after
   each batch (`del pipe; torch.cuda.empty_cache()` or vendor-provided unload). Ollama
   vision runs only *after* generation unloads. Budget: 10 GB VRAM, never co-load.
3. **Reproducibility.** `assets.meta_json` stores provider, full caption, seed, palette
   hash, and all params. `sfxg regen <id>` must be byte-identical. Procedural actions are
   re-rendered from metadata; video actions replay the stored raw clip frames under
   `assets/<id>/raw/<action>/` (with hashes). Cross-machine video generation is not
   byte-identical — the stored clip is the anchor. All randomness seeded;
   no wall-clock or unseeded RNG anywhere in generation or effects.
4. **Safety.** `subprocess` with list args, never `shell=True`. Asset ids:
   `^[a-z0-9]+(-[a-z0-9]+)*$`; fx ids allow exactly one `category/name` slash. Resolve
   every path and assert it stays inside the workspace. Server binds `127.0.0.1` only.
   No telemetry, no runtime network except localhost Ollama.
5. **Vendor purity.** Never modify `vendor/` except pixelfx effect files. Author effects
   in `project/fx/<category>/<name>.js`, copy into `vendor/pixelfx/src/fx/` for rendering,
   copy back after edits. `vendor/` is gitignored; `doctor` pins and verifies commits.
6. **State machine.** Status transitions (`draft → generating → normalizing → review →
   approved|rejected → exported`) happen only in `pipeline.py`; illegal transitions raise.
7. **UI.** `web/index.html` is a single file, inline CSS/JS, zero CDN/external fonts.
   Dark/light toggle (default dark), card grid, tabs, SSE progress, Settings tab.

## Repo map
```
spritefxgen/  cli.py server.py config.py db.py queue.py pipeline.py
  providers/  base.py rdflow.py pixelfx.py imports.py fake.py
  imaging/    normalize.py contactsheet.py packer.py palette.py animator.py quality.py
  review/     vlm.py rubric.py
  web/        index.html
project/      project.json palette.hex assets/ fx/ atlases/ CREDITS.md sfxg.db
vendor/       rd-flow-64/  pixelfx/          (gitignored, cloned by setup)
tests/        unit/ acceptance/test_m0..m7.py
skills/       rdflow-captions/ pixelfx-authoring/ sprite-review/
SPEC.md PROMPT.md BUILDLOG.md DOCS.md README.md pyproject.toml
```

## Commands
```bash
# setup
git clone https://github.com/Retro-Diffusion/rd-flow-64 vendor/rd-flow-64
git clone https://github.com/patch-gg/pixelfx vendor/pixelfx
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r vendor/rd-flow-64/requirements.txt
pip install -e .[dev]        # typer fastapi uvicorn pillow numpy rectpack httpx + pytest ruff

sfxg doctor                  # environment + vendor + weights check
sfxg add "ember fox" --size 64 --provider rdflow --animate
sfxg animate <id> --actions all          # nine tuned states, procedural rig
sfxg animate <id> --actions walk --backend video --video-provider wan  # local Wan 2.2
pytest -m "not gpu"          # default suite — must pass CPU-only, uses fake provider
pytest -m gpu                # real generation gates, this machine only
ruff check . && ruff format --check .
sfxg serve                   # dashboard
```

### Wan 2.2 video backend setup
```bash
# Production AI animation: Wan 2.2 I2V-A14B Q3_K_M GGUF + pixel-animate LoRA via ComfyUI portable.
# Extract ComfyUI_windows_portable_nvidia.7z into vendor/comfyui-portable/
git clone https://github.com/city96/ComfyUI-GGUF vendor/comfyui-portable/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI-GGUF
git clone https://github.com/princepainter/ComfyUI-PainterNodes vendor/comfyui-portable/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI-PainterNodes
vendor/comfyui-portable/ComfyUI_windows_portable/python_embeded/python.exe -m pip install gguf soundfile
hf download bullerwins/Wan2.2-I2V-A14B-GGUF --include "wan2.2_i2v_*_14B_Q3_K_M.gguf" --local-dir vendor/wan14b-gguf
hf download Comfy-Org/Wan_2.2_ComfyUI_Repackaged --include "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" --include "split_files/vae/wan_2.1_vae.safetensors" --include "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_*_noise.safetensors" --local-dir vendor/wan14b-comfy
hf download styly-agents/Wan2-2-pixel-animate --include "wan2.2_animate_adapter_model.safetensors" --local-dir vendor/wan2.2-pixel-lora
# extra_model_paths.yaml points ComfyUI at vendor/wan14b-gguf, vendor/wan14b-comfy/split_files, vendor/wan2.2-pixel-lora.
# The provider starts/stops ComfyUI, submits PainterI2V, and /free's models after each batch.
# 832x480, 45 frames, 4 steps, DDIM, CFG 1.1, shift 5.0, motion 1.15: ~157 s, peak ~12 GB with --lowvram.
```

The older TI2V-5B diffusers path (`--video-provider wan`) remains experimental and
fidelity-gated; auto mode selects ComfyUI when the portable install is present.

## Code style
- Python 3.11+, full type hints. Dataclasses for domain objects; pydantic only at the
  API boundary. stdlib `sqlite3` (no ORM); `PRAGMA user_version` + simple migrations.
- `imaging/` is pure functions (numpy/Pillow) — no DB, no IO side effects, unit-testable
  with golden-image hashes.
- Providers implement the `Provider` Protocol from `providers/base.py`; `fake.py`
  produces deterministic placeholder images for tests and demos.
- Logging via `logging`, captured into `jobs.log`; typed exceptions, no bare `except`.
- `pathlib` everywhere; `shutil.which` for `node` / Pixelorama discovery.

## Testing & workflow
- Every milestone has `tests/acceptance/test_mX.py` mirroring its SPEC gate. A failing
  gate is never skipped, deleted, or weakened — fix it or ask the human.
- Conventional commits (`feat(m2): ...`, `fix:`, `test:`), tag `mX` when its gate passes.
- `BUILDLOG.md`: milestone checklist, decisions, and any vendor-API deviations from SPEC.
- Milestones run strictly in order M0 → M7.

## Verified vendor API notes (re-check source before use)
- **RD Flow:** `from rdflow import Pipeline; pipe = Pipeline.load();
  imgs = pipe(caption, n=4, seed=s)` → 64×64 RGBA PIL images. Palette pass-through
  exists — read the vendor README/`generate.py` for the exact kwarg. Captions must be
  120–200 words (repo ships a caption-writer system prompt). 64×64 only; no text/letters.
- **pixelfx:** `node tools/{new,render,check,act,list}.mjs` with `cwd=vendor/pixelfx`.
  Contact sheets land in `records/<id>/contact.png`. `--sheet` emits PNG + Aseprite-style
  JSON with `meta.pixelfx` (fps, loop, columns, pivot, act). Palette via `--opts`.
- **Pixelorama (M7):** `Pixelorama.x86_64 --headless --quit -- --spritesheet --json
  -o out.png in.pxo`.
- **Ollama:** `POST http://127.0.0.1:11434/api/chat`, base64 images; triage only, after
  GPU unload. Human approval is always final.