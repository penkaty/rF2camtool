# `rF2camtool` Repository Instructions

Standalone track-agnostic Python package (`src/rf2camtool/`) for rFactor 2 multi-track layout discovery, GMT3 geometry & lowest-LOD tree parsing, hairpin-safe spectator/flightpath `.cam` generation/auditing, and the interactive Fullscreen `WASD` WebGL 3D camera studio.

- **Parent Project Space:** When opened inside `rfactor-dev/`, shared rF2 domain knowledge and skills (`rf2-tracks`, `rf2-kb`, etc.) live in [`../AGENTS.md`](../AGENTS.md) and `../.agents/skills/`.
- **Architecture & Findings:** Read [`docs/rf2_camera_pipeline.md`](docs/rf2_camera_pipeline.md) before modifying GMT3 parsing, `.cam` math, flightpath interpolation, or hairpin solver invariants.

## Commands
- **CodeGraph Navigation (use before `read_file` slices on `cam_viewer.py`/`cam_gen.py`):** MCP `codegraph_explore`/`codegraph_node` (when opened at `rF2camtool/`), or CLI `codegraph explore|node|callers|impact -p . "<query>"` (run `codegraph sync .` after large refactors/branch switches).
- **Instant Browser Studio:** `uv run rf2-cam-viewer` (or `launch_studio.bat`) — opens browser with folder picker + auto-detected tracks
- **Standard CLI:** `uv run rf2-gmt ...`, `uv run rf2-cam-gen --track <path> ...`, `uv run python -m unittest discover -s tests -v`
- **Restricted sandbox** (when `uv` cannot access `%APPDATA%`): `.\.venv\Scripts\python.exe -m rf2camtool.cam_gen ...`, `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`

## Key Invariants & Hygiene
- **Track-Agnostic Repo:** Keep zero track-specific names, prefixes, or hardcoded track paths in tracked files (`src/`, `tests/`, `docs/`, `README.md`). Tests use self-contained synthetic fixtures.
- **`.CAM` Negated Coordinates:** `Position`, `ActivationLocation`, and `ControlPoint` store negated world coordinates `(-X, -Y, -Z)` relative to `.AIW`/`.GMT`; `Orientation=(pitch, yaw, 0)` points along `aim_world - cam_world`.
- **`.AIW` Safety:** `.AIW` `wp_width`/`wp_dwidth` can contain `30.0 m` open-cliff sentinels; keep shoulder clamping and 3-line (`left`/`center`/`right`) monotonicity checks intact.
- **Safe Backups & `.MAS` Integrity:** Always create timestamped `.bak` files in `_backups/` before editing loose `.cam` files, and never mutate `.MAS` archives in place (`.MAS` tracks export standalone `.cam` + `overrides.json` into `cache/<slug>/export/`).
- **Git Hygiene:** NEVER stage or commit `.codegraph/`, `.venv/`, `cache/`, `_backups/`, `.env`, or binary `.npz`/`.gmt`/`.cam`/`.aiw`/`.scn`/`.dds`/`.mas` track assets.
