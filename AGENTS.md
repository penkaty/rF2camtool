# `rF2camtool` Repository Instructions

Standalone Python package (`src/rf2camtool/`) for rFactor 2 GMT3 geometry parsing, hairpin-safe spectator `.cam` generation/auditing, and the WebGL 3D GMT peek review server.

- **Parent Project Space:** When opened inside `rfactor-dev/`, shared rF2 domain knowledge and skills (`rf2-tracks`, `rf2-kb`, etc.) live in [`../AGENTS.md`](../AGENTS.md) and `../.agents/skills/`.
- **Architecture & Findings:** Read [`docs/rf2_camera_pipeline.md`](docs/rf2_camera_pipeline.md) before modifying GMT3 parsing, `.cam` math, or hairpin solver invariants.

## Commands
- **Standard shell:** `uv run rf2-gmt ...`, `uv run rf2-cam-gen ...`, `uv run rf2-cam-viewer --serve --open`, `uv run python -m unittest discover -s tests -v`
- **Restricted sandbox** (when `uv` cannot access `%APPDATA%`): `.\.venv\Scripts\python.exe -m rf2camtool.cam_gen ...`, `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`

## Key Invariants & Hygiene
- `.CAM` `Position` and `ActivationLocation` store negated world coordinates `(-X, -Y, -Z)` relative to `.AIW`/`.GMT`; `Orientation=(pitch, yaw, 0)` points along `aim_world - cam_world`.
- `.AIW` `wp_width`/`wp_dwidth` can contain `30.0 m` open-cliff sentinels; keep shoulder clamping and 3-line (`left`/`center`/`right`) monotonicity checks intact.
- **Git Hygiene:** NEVER stage or commit `.venv/`, `cache/`, `_backups/`, `.env`, or binary `.npz`/`.gmt`/`.cam`/`.aiw`/`.scn`/`.dds` track assets.
