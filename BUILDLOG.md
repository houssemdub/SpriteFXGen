# BUILDLOG.md — SpriteFXGen Build Log

## Milestone Checklist
- [x] **M0 Scaffold:** `pyproject.toml` with `sfxg` entry point; `sfxg init` creates workspace + DB; `sfxg doctor` checks python/node/torch+CUDA/VRAM/vendors/weights and reports green; `pytest` + `ruff` wired and clean.
- [x] **M1 Stills:** `sfxg add "a red health potion" --kind still --size 32 --seed 7 --n 4` → 4 normalized, palette-locked 32×32 PNGs + contact sheets in library; `sfxg regen <id>` is byte-identical (hash-asserted test).
- [x] **M2 FX:** `sfxg fx render ice/frost-nova` with the master palette → sheet + Aseprite-style JSON ingested; `sfxg fx check` passes; `meta.pixelfx.act` timing preserved in asset metadata.
- [x] **M3 Review:** Contact sheets (1×/3×) + GIF auto-built for every asset; `sfxg review <id>` (VLM triage optional) and `sfxg approve <id>` work via CLI and API; human approval is the final gate.
- [ ] **M4 Export:** `sfxg export --atlas game --padding 2 --extrude` → one atlas PNG + Aseprite json-hash JSON that loads in Phaser/Godot; `CREDITS.md` correct (pixelfx MIT, LPC/CC0 rows, no weights, no pixelfx gallery fonts).
- [ ] **M5 Dashboard:** `sfxg serve` → `127.0.0.1:8710`: single inline HTML file, tabs Library/Generate/Review/Atlases/Settings, card grid + status badges, dark/light toggle, SSE job progress, 1×/3× viewer with approve/reject, Settings persisted to `project.json`.
- [ ] **M6 Imports:** `sfxg import pack.png --grid 16 --license CC0 --credit "Kenney"` → sliced, normalized, credited assets.
- [ ] **M7 Polish:** Batch queue, Pixelorama round-trip (`--headless` export re-import), README quickstart that reproduces M1 from scratch, complete `sfxg --help`.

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
