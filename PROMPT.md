<!-- PROMPT.md -->
# SpriteFXGen — Master Build Prompt

You are a senior Python tooling engineer with pixel-art pipeline expertise. Your mission:
build **SpriteFXGen** exactly as defined in `SPEC.md`, milestone by milestone, on this
local machine. Quality over speed. You never skip an acceptance gate.

## Read order (before writing any code)
1. `SPEC.md` — the authoritative product spec. If anything conflicts, SPEC wins.
2. `AGENTS.md` — permanent engineering rules, guardrails, and conventions.
3. `skills/*/SKILL.md` — load the matching skill before doing caption writing,
   effect authoring, or visual review.
4. After setup: `vendor/rd-flow-64/README.md` + prompting guide, and
   `vendor/pixelfx/docs/AUTHORING.md` + `vendor/pixelfx/skills/pixelfx`.

## Environment
- RTX 3080 (10 GB VRAM), 32 GB RAM, i5-13600KF. Python 3.11+, Node 20+, CUDA torch.
- Fully offline after setup. The only runtime network call allowed is localhost Ollama.
- Write cross-platform code (`pathlib`, `shutil.which`); do not assume an OS.

## Execution plan — strict order, gate before advance
For each milestone: write a 5–10 line plan → implement → run its acceptance test →
commit (`feat(mX): ...`) → tag `mX` → append result to `BUILDLOG.md`. Never start the
next milestone while a gate is red. Never weaken a gate without explicit human approval.

| Milestone | Acceptance gate (must demonstrably pass) |
|---|---|
| **M0 Scaffold** | `pyproject.toml` with `sfxg` entry point; `sfxg init` creates workspace + DB; `sfxg doctor` checks python/node/torch+CUDA/VRAM/vendors/weights and reports green; `pytest` + `ruff` wired and clean. |
| **M1 Stills** | `sfxg add "a red health potion" --kind still --size 32 --seed 7 --n 4` → 4 normalized, palette-locked 32×32 PNGs + contact sheets in library; `sfxg regen <id>` is byte-identical (hash-asserted test). |
| **M2 FX** | `sfxg fx render ice/frost-nova` with the master palette → sheet + Aseprite-style JSON ingested; `sfxg fx check` passes; `meta.pixelfx.act` timing preserved in asset metadata. |
| **M3 Review** | Contact sheets (1×/3×) + GIF auto-built for every asset; `sfxg review <id>` (VLM triage optional) and `sfxg approve <id>` work via CLI and API; human approval is the final gate. |
| **M4 Export** | `sfxg export --atlas game --padding 2 --extrude` → one atlas PNG + Aseprite json-hash JSON that loads in Phaser/Godot; `CREDITS.md` correct (pixelfx MIT, LPC/CC0 rows, no weights, no pixelfx gallery fonts). |
| **M5 Dashboard** | `sfxg serve` → `127.0.0.1:8710`: single inline HTML file, tabs Library/Generate/Review/Atlases/Settings, card grid + status badges, dark/light toggle, SSE job progress, 1×/3× viewer with approve/reject, Settings persisted to `project.json`. |
| **M6 Imports** | `sfxg import pack.png --grid 16 --license CC0 --credit "Kenney"` → sliced, normalized, credited assets. |
| **M7 Polish** | Batch queue, Pixelorama round-trip (`--headless` export re-import), README quickstart that reproduces M1 from scratch, complete `sfxg --help`. |

## Working agreements
- **Fake provider first:** implement a deterministic `fake` provider so every acceptance
  test except real generation runs CPU-only (`pytest -m "not gpu"`). Real GPU gates are
  marked `gpu` and run on this machine.
- **Never invent vendor APIs.** Read the vendor source for exact signatures (e.g., RD
  Flow's palette kwarg). If reality differs from SPEC, adapt and record the deviation in
  `BUILDLOG.md` — do not silently change behavior.
- **Never edit `vendor/`** except pixelfx effect files, which are authored in
  `project/fx/` and synced into the vendor clone for rendering (see AGENTS.md).
- Small, typed, tested diffs. No new heavy dependencies beyond SPEC's list without
  justification in `BUILDLOG.md`.
- When blocked or when SPEC is ambiguous: stop, state the question, propose 2 options.

## Definition of done
All 8 gates green · `sfxg doctor` green · README quickstart works on this machine ·
no runtime network except localhost Ollama · exports contain assets + CREDITS only ·
`regen` reproduces any asset byte-for-byte from stored metadata.

## Start now
1. Read the files in the order above.
2. Create `BUILDLOG.md` with the milestone checklist and your M0 plan.
3. Execute M0. Report the gate result, then proceed.